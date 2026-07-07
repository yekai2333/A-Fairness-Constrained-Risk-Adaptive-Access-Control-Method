"""Validation-only fairness post-processing for high-risk access decisions."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from src.models import access_decisions


@dataclass(frozen=True)
class FairnessThresholdResult:
    thresholds: dict
    validation_metrics: dict
    feasible: bool
    search_results: pd.DataFrame


@dataclass(frozen=True)
class JointFairnessCalibrationResult:
    selected: FairnessThresholdResult
    beta: float
    fnr_limit: float
    comparison: pd.DataFrame


def select_thresholds_from_search(search, beta, fnr_limit):
    """Re-rank one cached threshold grid for a new fairness strength."""
    ranked = search.copy()
    performance_column = (
        "cv_macro_f1" if "cv_macro_f1" in ranked else "macro_f1"
    )
    fairness_column = (
        "cv_fairness_loss" if "cv_fairness_loss" in ranked else "fairness_loss"
    )
    regularization = (
        ranked["regularization_cost"]
        if "regularization_cost" in ranked
        else 0.0
    )
    ranked["objective"] = (
        1.0
        - ranked[performance_column]
        + float(beta) * ranked[fairness_column]
        + regularization
    )
    ranked["feasible"] = ranked["high_risk_fnr"] <= float(fnr_limit)
    feasible = ranked[ranked["feasible"]]
    selection_pool = feasible if not feasible.empty else ranked
    order = (
        ["objective", "high_risk_fnr", "fairness_loss"]
        if not feasible.empty
        else ["high_risk_fnr", "objective", "fairness_loss"]
    )
    selected = selection_pool.sort_values(order).iloc[0]
    metrics = {
        key: selected[key]
        for key in [
            "macro_f1",
            "high_risk_fnr",
            "delta_fpr",
            "delta_fnr",
            "fairness_loss",
            "objective",
        ]
    }
    metrics["cv_folds"] = int(
        selected.get("cv_folds", selected.get("effective_cv_folds", 1))
    )
    metrics["eligible_groups"] = selected.get("eligible_groups", "")
    return FairnessThresholdResult(
        thresholds=selected["thresholds"],
        validation_metrics=metrics,
        feasible=bool(selected["feasible"]),
        search_results=ranked,
    )


def _safe_rate(numerator, denominator):
    return float(numerator / denominator) if denominator else np.nan


def group_fairness_metrics(y_true, y_pred, groups, access_actions=None):
    """Compute high-risk equalized-odds and action-rate gaps."""
    frame = pd.DataFrame(
        {
            "true": pd.Series(y_true).to_numpy(),
            "pred": pd.Series(y_pred).to_numpy(),
            "group": pd.Series(groups).fillna("missing").astype(str).to_numpy(),
        }
    )
    if access_actions is not None:
        frame["action"] = pd.Series(access_actions).to_numpy()

    rows = []
    for group, subset in frame.groupby("group", sort=True):
        true_high = subset["true"].eq("high")
        pred_high = subset["pred"].eq("high")
        tp = int((true_high & pred_high).sum())
        fp = int((~true_high & pred_high).sum())
        tn = int((~true_high & ~pred_high).sum())
        fn = int((true_high & ~pred_high).sum())
        row = {
            "group": group,
            "count": len(subset),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "fpr": _safe_rate(fp, fp + tn),
            "fnr": _safe_rate(fn, tp + fn),
            "tpr": _safe_rate(tp, tp + fn),
        }
        if access_actions is not None:
            row["deny_rate"] = float(
                subset["action"].isin(["deny", "quarantine"]).mean()
            )
            row["secondary_auth_rate"] = float(
                subset["action"].eq("secondary_authentication").mean()
            )
        rows.append(row)

    per_group = pd.DataFrame(rows)

    def gap(column):
        valid = per_group[column].dropna()
        # A between-group gap is undefined unless at least two groups have
        # valid denominators for the requested rate.
        return (
            float(valid.max() - valid.min())
            if len(valid) >= 2
            else np.nan
        )

    summary = {
        "delta_fpr": gap("fpr"),
        "delta_fnr": gap("fnr"),
        "delta_tpr": gap("tpr"),
    }
    summary["equalized_odds_difference"] = 0.5 * (
        summary["delta_fpr"] + summary["delta_tpr"]
    )
    summary["equal_opportunity_difference"] = summary["delta_tpr"]
    if access_actions is not None:
        summary["deny_rate_difference"] = gap("deny_rate")
        summary["secondary_auth_rate_difference"] = gap("secondary_auth_rate")
    return summary, per_group


def apply_group_thresholds(probabilities, groups, thresholds):
    """Adjust only the high-risk boundary; retain low/medium argmax otherwise."""
    if probabilities is None or "high" not in probabilities:
        raise ValueError("Class probabilities with a 'high' column are required")
    missing = sorted(set(pd.Series(groups).astype(str)) - set(thresholds))
    if missing:
        raise ValueError(f"Missing fairness thresholds for groups: {missing}")

    group_values = pd.Series(groups, index=probabilities.index).astype(str)
    threshold_values = group_values.map(thresholds).astype(float)
    high = probabilities["high"].ge(threshold_values)
    non_high_columns = [column for column in ["low", "medium"] if column in probabilities]
    if len(non_high_columns) != 2:
        raise ValueError("Both low and medium class probabilities are required")
    labels = probabilities[non_high_columns].idxmax(axis=1)
    labels.loc[high] = "high"
    labels.name = "predicted_risk_label"
    return labels


def _candidate_metrics(y_true, y_pred, groups):
    fairness, _ = group_fairness_metrics(y_true, y_pred, groups)
    high_mask = pd.Series(y_true).eq("high").to_numpy()
    pred_high = pd.Series(y_pred).eq("high").to_numpy()
    high_fnr = float((~pred_high[high_mask]).mean()) if high_mask.any() else 0.0
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    fairness_loss = fairness["delta_fpr"] + fairness["delta_fnr"]
    return {
        "macro_f1": macro_f1,
        "high_risk_fnr": high_fnr,
        "delta_fpr": fairness["delta_fpr"],
        "delta_fnr": fairness["delta_fnr"],
        "fairness_loss": fairness_loss,
    }


def joint_calibrate_group_thresholds(
    probabilities,
    y_true,
    groups,
    candidates,
    beta_values,
    fnr_limits,
    *,
    max_macro_f1_drop=0.02,
    **calibration_kwargs,
):
    """Select beta and rho using validation data only.

    Eligible configurations must satisfy their security bound and retain
    baseline Macro-F1 within ``max_macro_f1_drop``. Among them, fairness loss
    is minimized; validation Macro-F1 and FNR break ties.
    """
    baseline_labels = probabilities.idxmax(axis=1)
    baseline = _candidate_metrics(y_true, baseline_labels, groups)
    rows = []
    results = {}
    # The candidate search depends on beta but not on the FNR limit. Reuse
    # each beta-specific search for all rho/FNR limits instead of repeating
    # the expensive coordinate search.
    for beta in beta_values:
        initial = calibrate_group_thresholds(
            probabilities,
            y_true,
            groups,
            candidates,
            beta=float(beta),
            fnr_limit=float(fnr_limits[0]),
            **calibration_kwargs,
        )
        for fnr_limit in fnr_limits:
            result = select_thresholds_from_search(
                initial.search_results,
                beta=float(beta),
                fnr_limit=float(fnr_limit),
            )
            metrics = result.validation_metrics
            performance_ok = (
                metrics["macro_f1"]
                >= baseline["macro_f1"] - float(max_macro_f1_drop)
            )
            eligible = bool(result.feasible and performance_ok)
            row = {
                "beta": float(beta),
                "fnr_limit": float(fnr_limit),
                "macro_f1": metrics["macro_f1"],
                "high_risk_fnr": metrics["high_risk_fnr"],
                "delta_fpr": metrics["delta_fpr"],
                "delta_fnr": metrics["delta_fnr"],
                "fairness_loss": metrics["fairness_loss"],
                "objective": metrics["objective"],
                "security_feasible": result.feasible,
                "performance_feasible": performance_ok,
                "eligible": eligible,
                "thresholds": result.thresholds,
            }
            rows.append(row)
            results[(float(beta), float(fnr_limit))] = result

    comparison = pd.DataFrame(rows)
    eligible = comparison[comparison["eligible"]]
    if not eligible.empty:
        selected_row = eligible.sort_values(
            ["fairness_loss", "macro_f1", "high_risk_fnr", "beta", "fnr_limit"],
            ascending=[True, False, True, True, True],
        ).iloc[0]
    else:
        security_feasible = comparison[comparison["security_feasible"]]
        pool = security_feasible if not security_feasible.empty else comparison
        selected_row = pool.sort_values(
            ["high_risk_fnr", "fairness_loss", "macro_f1"],
            ascending=[True, True, False],
        ).iloc[0]
    key = (float(selected_row["beta"]), float(selected_row["fnr_limit"]))
    return JointFairnessCalibrationResult(
        selected=results[key],
        beta=key[0],
        fnr_limit=key[1],
        comparison=comparison,
    )


def calibrate_group_thresholds(
    probabilities,
    y_true,
    groups,
    candidates,
    beta,
    fnr_limit,
    cv_folds=1,
    min_group_class_samples=1,
    threshold_regularization=0.0,
    default_threshold=0.5,
    random_seed=42,
    max_exhaustive_combinations=10_000,
):
    """Select group thresholds on validation data only.

    Exhaustive search is used for small grids. Larger grids use deterministic
    coordinate descent, which keeps experiments tractable for many groups.
    """
    group_values = pd.Series(groups, index=probabilities.index).astype(str)
    unique_groups = sorted(group_values.unique())
    candidate_values = tuple(float(value) for value in candidates)
    if not candidate_values:
        raise ValueError("At least one threshold candidate is required")

    labels = pd.Series(y_true, index=probabilities.index)
    group_support = {}
    eligible_groups = []
    for group in unique_groups:
        mask = group_values.eq(group)
        high_count = int(labels.loc[mask].eq("high").sum())
        non_high_count = int((~labels.loc[mask].eq("high")).sum())
        group_support[group] = {
            "high": high_count,
            "non_high": non_high_count,
            "eligible": (
                high_count >= int(min_group_class_samples)
                and non_high_count >= int(min_group_class_samples)
            ),
        }
        if group_support[group]["eligible"]:
            eligible_groups.append(group)

    folds = []
    requested_folds = int(cv_folds)
    if requested_folds > 1:
        strata = group_values + "|" + labels.astype(str)
        smallest_stratum = int(strata.value_counts().min())
        actual_folds = min(requested_folds, smallest_stratum)
        if actual_folds >= 2:
            splitter = StratifiedKFold(
                n_splits=actual_folds,
                shuffle=True,
                random_state=int(random_seed),
            )
            folds = [validation for _, validation in splitter.split(probabilities, strata)]

    def evaluate_thresholds(thresholds):
        prediction = apply_group_thresholds(
            probabilities, group_values, thresholds
        )
        metrics = _candidate_metrics(labels, prediction, group_values)
        if folds:
            fold_metrics = [
                _candidate_metrics(
                    labels.iloc[index],
                    prediction.iloc[index],
                    group_values.iloc[index],
                )
                for index in folds
            ]
            metrics["cv_macro_f1"] = float(
                np.mean([item["macro_f1"] for item in fold_metrics])
            )
            metrics["cv_fairness_loss"] = float(
                np.mean([item["fairness_loss"] for item in fold_metrics])
            )
        else:
            metrics["cv_macro_f1"] = metrics["macro_f1"]
            metrics["cv_fairness_loss"] = metrics["fairness_loss"]
        varied = [thresholds[group] for group in eligible_groups]
        metrics["threshold_penalty"] = (
            float(np.mean([(value - default_threshold) ** 2 for value in varied]))
            if varied
            else 0.0
        )
        metrics["regularization_cost"] = (
            float(threshold_regularization) * metrics["threshold_penalty"]
        )
        metrics["objective"] = (
            1.0
            - metrics["cv_macro_f1"]
            + float(beta) * metrics["cv_fairness_loss"]
            + metrics["regularization_cost"]
        )
        metrics["feasible"] = metrics["high_risk_fnr"] <= fnr_limit
        metrics["thresholds"] = dict(thresholds)
        return metrics

    combinations = len(candidate_values) ** len(eligible_groups)
    if combinations <= max_exhaustive_combinations:
        threshold_vectors = product(candidate_values, repeat=len(eligible_groups))
    else:
        current = {group: float(default_threshold) for group in unique_groups}
        vectors = [tuple(current[group] for group in eligible_groups)]
        for _ in range(5):
            changed = False
            for group in eligible_groups:
                scored = []
                for value in candidate_values:
                    trial = dict(current)
                    trial[group] = value
                    metrics = evaluate_thresholds(trial)
                    scored.append(
                        (
                            not metrics["feasible"],
                            metrics["objective"],
                            value,
                        )
                    )
                selected = min(scored)[2]
                changed |= selected != current[group]
                current[group] = selected
                vectors.append(tuple(current[name] for name in eligible_groups))
            if not changed:
                break
        threshold_vectors = dict.fromkeys(vectors)

    rows = []
    for vector in threshold_vectors:
        thresholds = {group: float(default_threshold) for group in unique_groups}
        thresholds.update(dict(zip(eligible_groups, vector)))
        metrics = evaluate_thresholds(thresholds)
        rows.append(metrics)

    search = pd.DataFrame(rows)
    result = select_thresholds_from_search(search, beta, fnr_limit)
    validation_metrics = dict(result.validation_metrics)
    validation_metrics["cv_folds"] = len(folds) if folds else 1
    validation_metrics["eligible_groups"] = len(eligible_groups)
    validation_metrics["total_groups"] = len(unique_groups)
    validation_metrics["group_support"] = group_support
    return FairnessThresholdResult(
        thresholds=result.thresholds,
        validation_metrics=validation_metrics,
        feasible=result.feasible,
        search_results=result.search_results,
    )


def fairness_adjusted_prediction(base_prediction, groups, thresholds):
    """Return a BaselinePrediction-compatible fairness-adjusted prediction."""
    labels = apply_group_thresholds(
        base_prediction.class_probabilities,
        groups,
        thresholds,
    )
    return type(base_prediction)(
        base_prediction.risk_score,
        labels,
        access_decisions(labels),
        base_prediction.class_probabilities,
    )
