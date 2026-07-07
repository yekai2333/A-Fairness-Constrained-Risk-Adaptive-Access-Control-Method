"""Shared train/validation/test pipeline for fairness-aware experiments."""

from dataclasses import dataclass
from time import perf_counter

import pandas as pd
import numpy as np
from sklearn.metrics import f1_score

from src.baselines import (
    BaselinePrediction,
    fit_ours_supervised_calibration,
    predict_ours_supervised_calibration,
)
from src.models import access_decisions
from src.fairness import (
    calibrate_group_thresholds,
    fairness_adjusted_prediction,
    group_fairness_metrics,
    joint_calibrate_group_thresholds,
    select_thresholds_from_search,
)
from src.metrics import evaluate_classification
from src.preprocess import fit_preprocessor, transform_dataset
from src.randomized_fairness import (
    apply_randomized_eo,
    fit_security_constrained_randomized_eo,
)


@dataclass(frozen=True)
class FairnessExperimentResult:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    fitted_model: object
    preprocessing_artifacts: object
    calibration: object
    base_prediction: object
    fair_prediction: object
    metrics: pd.DataFrame
    group_metrics: pd.DataFrame
    threshold_search: pd.DataFrame
    tradeoff: pd.DataFrame
    joint_calibration: pd.DataFrame
    randomized_search: pd.DataFrame
    training_time_seconds: float
    base_inference_time_seconds: float
    fairness_time_seconds: float


def _apply_class_thresholds(prediction, high_threshold, medium_threshold):
    probabilities = prediction.class_probabilities
    labels = probabilities[["low", "medium"]].idxmax(axis=1)
    high = probabilities["high"].ge(float(high_threshold))
    labels.loc[high] = "high"
    medium = (~high) & probabilities["medium"].ge(float(medium_threshold))
    labels.loc[medium] = "medium"
    labels.name = "predicted_risk_label"
    return BaselinePrediction(
        prediction.risk_score,
        labels,
        access_decisions(labels),
        probabilities,
    )


def _calibrate_class_thresholds(prediction, y_true, settings):
    base_f1 = f1_score(y_true, prediction.risk_level, average="macro", zero_division=0)
    high_mask = pd.Series(y_true, index=prediction.risk_level.index).eq("high")
    base_fnr = float(prediction.risk_level.loc[high_mask].ne("high").mean())
    best = (base_f1, 0.5, 0.5, base_fnr)
    for high_threshold in settings.get("high_candidates", [0.5]):
        for medium_threshold in settings.get("medium_candidates", [0.5]):
            candidate = _apply_class_thresholds(
                prediction, high_threshold, medium_threshold
            )
            macro_f1 = f1_score(
                y_true, candidate.risk_level, average="macro", zero_division=0
            )
            fnr = float(candidate.risk_level.loc[high_mask].ne("high").mean())
            security_bound = max(
                float(settings.get("absolute_fnr_limit", 0.20)),
                base_fnr + float(settings.get("relative_fnr_tolerance", 0.02)),
            )
            if fnr <= security_bound and macro_f1 > best[0]:
                best = (float(macro_f1), float(high_threshold), float(medium_threshold), fnr)
    minimum_gain = float(settings.get("minimum_macro_f1_gain", 0.001))
    applied = best[0] >= base_f1 + minimum_gain
    return {
        "applied": applied,
        "base_macro_f1": base_f1,
        "macro_f1": best[0],
        "high_threshold": best[1] if applied else 0.5,
        "medium_threshold": best[2] if applied else 0.5,
        "high_risk_fnr": best[3] if applied else base_fnr,
    }


def _evaluate(test, prediction, model_name, elapsed, group_column):
    metrics = evaluate_classification(
        test["true_risk_label"],
        prediction.risk_level,
        elapsed,
        high_risk_score=prediction.risk_score,
        model_name=model_name,
    )
    fairness, per_group = group_fairness_metrics(
        test["true_risk_label"],
        prediction.risk_level,
        test[group_column],
        prediction.access_decision,
    )
    metrics.update(fairness)
    per_group.insert(0, "model", model_name)
    return metrics, per_group


def run_fairness_experiment(
    train_raw,
    validation_raw,
    test_raw,
    config,
    *,
    already_preprocessed=False,
    metadata=None,
):
    """Run one leakage-safe experiment.

    Model fitting uses train only, fairness thresholds use validation only,
    and all reported performance metrics use test only.
    """
    fairness_settings = config["fairness"]
    group_column = fairness_settings["group_column"]
    for split_name, frame in [
        ("train", train_raw),
        ("validation", validation_raw),
        ("test", test_raw),
    ]:
        if frame.empty:
            raise ValueError(f"{split_name} split must not be empty")
        if group_column not in frame:
            raise ValueError(f"{split_name} split lacks fairness group '{group_column}'")

    if already_preprocessed:
        artifacts = None
        train = train_raw.copy()
        validation = validation_raw.copy()
        test = test_raw.copy()
    else:
        artifacts = fit_preprocessor(train_raw, config)
        train = transform_dataset(train_raw, artifacts)
        validation = transform_dataset(validation_raw, artifacts)
        test = transform_dataset(test_raw, artifacts)

    start = perf_counter()
    fitted = fit_ours_supervised_calibration(train, config)
    training_time = perf_counter() - start
    validation_prediction = predict_ours_supervised_calibration(
        fitted, validation, config
    )
    class_threshold_settings = config.get("class_threshold_calibration", {})
    class_threshold_calibration = _calibrate_class_thresholds(
        validation_prediction,
        validation["true_risk_label"],
        class_threshold_settings,
    )
    if class_threshold_calibration["applied"]:
        validation_prediction = _apply_class_thresholds(
            validation_prediction,
            class_threshold_calibration["high_threshold"],
            class_threshold_calibration["medium_threshold"],
        )
    calibration_kwargs = dict(
        cv_folds=int(fairness_settings.get("cv_folds", 1)),
        min_group_class_samples=int(
            fairness_settings.get("min_group_class_samples", 1)
        ),
        threshold_regularization=float(
            fairness_settings.get("threshold_regularization", 0.0)
        ),
        default_threshold=float(fairness_settings.get("default_threshold", 0.5)),
        random_seed=int(config["random_seed"]),
        max_exhaustive_combinations=int(
            fairness_settings.get("max_exhaustive_combinations", 10_000)
        ),
    )
    joint_settings = fairness_settings.get("joint_validation", {})
    if joint_settings.get("enabled", False):
        joint = joint_calibrate_group_thresholds(
            validation_prediction.class_probabilities,
            validation["true_risk_label"],
            validation[group_column],
            fairness_settings["threshold_candidates"],
            joint_settings["beta_values"],
            joint_settings["fnr_limits"],
            max_macro_f1_drop=float(joint_settings["max_macro_f1_drop"]),
            **calibration_kwargs,
        )
        calibration = joint.selected
        selected_beta = joint.beta
        selected_fnr_limit = joint.fnr_limit
        joint_comparison = joint.comparison
    else:
        calibration = calibrate_group_thresholds(
            validation_prediction.class_probabilities,
            validation["true_risk_label"],
            validation[group_column],
            fairness_settings["threshold_candidates"],
            beta=float(fairness_settings["beta"]),
            fnr_limit=float(fairness_settings["fnr_limit"]),
            **calibration_kwargs,
        )
        selected_beta = float(fairness_settings["beta"])
        selected_fnr_limit = float(fairness_settings["fnr_limit"])
        joint_comparison = pd.DataFrame()

    start = perf_counter()
    base = predict_ours_supervised_calibration(fitted, test, config)
    if class_threshold_calibration["applied"]:
        base = _apply_class_thresholds(
            base,
            class_threshold_calibration["high_threshold"],
            class_threshold_calibration["medium_threshold"],
        )
    base_time = perf_counter() - start
    start = perf_counter()
    fallback = fairness_settings.get("fallback", {})
    randomized_settings = fairness_settings.get("randomized_eo", {})
    if randomized_settings.get("enabled", False):
        randomized_model = fit_security_constrained_randomized_eo(
            validation_prediction,
            validation["true_risk_label"],
            validation[group_column],
            fnr_limit=selected_fnr_limit,
            max_macro_f1_drop=float(
                fallback.get("max_macro_f1_drop", 0.0)
            ),
            minimum_fairness_improvement=float(
                fallback.get("minimum_fairness_improvement", 0.0)
            ),
            adaptive_rescue_enabled=bool(
                randomized_settings.get("adaptive_rescue_enabled", False)
            ),
            relative_fnr_tolerance=float(
                randomized_settings.get("relative_fnr_tolerance", 0.0)
            ),
            rescue_max_macro_f1_drop=float(
                randomized_settings.get(
                    "rescue_max_macro_f1_drop",
                    fallback.get("max_macro_f1_drop", 0.0),
                )
            ),
            gamma_values=(
                np.linspace(
                    0.0,
                    1.0,
                    int(randomized_settings["mixing_grid_size"]) + 1,
                )[1:]
                if "mixing_grid_size" in randomized_settings
                else randomized_settings.get(
                    "gamma_values", [0.25, 0.5, 0.75, 1.0]
                )
            ),
            grid_size=int(randomized_settings.get("grid_size", 100)),
            random_seed=int(config["random_seed"]),
            selection_fairness_weight=float(
                randomized_settings.get("selection_fairness_weight", 0.5)
            ),
            selection_fnr_weight=float(
                randomized_settings.get("selection_fnr_weight", 0.5)
            ),
        )
        fair = apply_randomized_eo(
            randomized_model, base, test[group_column]
        )
        fairness_applied = randomized_model.applied
        fallback_reason = randomized_model.fallback_reason
        validation_details = randomized_model.validation_metrics
        base_fairness_loss = validation_details.get(
            "base_fairness_loss", float("nan")
        )
        adjusted_fairness_loss = validation_details.get(
            "fairness_loss", base_fairness_loss
        )
        randomized_gamma = randomized_model.mixing_strength
        fairness_constraint_mode = validation_details.get(
            "constraint_mode", "fallback"
        )
        fairness_security_bound = validation_details.get(
            "security_bound", selected_fnr_limit
        )
        fairness_method = "security_constrained_randomized_eo"
        randomized_search = randomized_model.search_results.copy()
    else:
        validation_fair = fairness_adjusted_prediction(
            validation_prediction,
            validation[group_column],
            calibration.thresholds,
        )
        base_validation_fairness, _ = group_fairness_metrics(
            validation["true_risk_label"],
            validation_prediction.risk_level,
            validation[group_column],
        )
        adjusted_validation_fairness, _ = group_fairness_metrics(
            validation["true_risk_label"],
            validation_fair.risk_level,
            validation[group_column],
        )
        base_fairness_loss = (
            base_validation_fairness["delta_fpr"]
            + base_validation_fairness["delta_fnr"]
        )
        adjusted_fairness_loss = (
            adjusted_validation_fairness["delta_fpr"]
            + adjusted_validation_fairness["delta_fnr"]
        )
        base_validation_f1 = f1_score(
            validation["true_risk_label"],
            validation_prediction.risk_level,
            average="macro",
            zero_division=0,
        )
        adjusted_validation_f1 = f1_score(
            validation["true_risk_label"],
            validation_fair.risk_level,
            average="macro",
            zero_division=0,
        )
        validation_high = validation["true_risk_label"].eq("high")
        adjusted_validation_fnr = (
            float(
                validation_fair.risk_level.loc[validation_high]
                .ne("high")
                .mean()
            )
            if validation_high.any()
            else 0.0
        )
        fairness_applied = True
        fallback_failures = []
        if fallback.get("enabled", False):
            fairness_improved = (
                adjusted_fairness_loss
                <= base_fairness_loss
                - float(fallback.get("minimum_fairness_improvement", 0.0))
            )
            performance_retained = (
                adjusted_validation_f1
                >= base_validation_f1
                - float(fallback.get("max_macro_f1_drop", 0.0))
            )
            security_satisfied = adjusted_validation_fnr <= selected_fnr_limit
            if not fairness_improved:
                fallback_failures.append("fairness_not_improved")
            if not performance_retained:
                fallback_failures.append("macro_f1_drop_exceeded")
            if not security_satisfied:
                fallback_failures.append("fnr_limit_exceeded")
            fairness_applied = not fallback_failures
        fallback_reason = (
            "applied" if fairness_applied else "|".join(fallback_failures)
        )
        fair = (
            fairness_adjusted_prediction(
                base, test[group_column], calibration.thresholds
            )
            if fairness_applied
            else base
        )
        randomized_gamma = 0.0
        fairness_constraint_mode = "deterministic"
        fairness_security_bound = selected_fnr_limit
        fairness_method = "deterministic_group_thresholds"
        randomized_search = pd.DataFrame()
    fairness_time = perf_counter() - start

    base_metrics, base_groups = _evaluate(
        test, base, "Proposed without fairness", base_time, group_column
    )
    fair_metrics, fair_groups = _evaluate(
        test,
        fair,
        "Proposed with fairness",
        base_time + fairness_time,
        group_column,
    )
    metadata = metadata or {}
    for row in [base_metrics, fair_metrics]:
        row["training_time_seconds"] = training_time
        row["fairness_thresholds_feasible"] = calibration.feasible
        row["fairness_cv_folds"] = calibration.validation_metrics["cv_folds"]
        row["fairness_eligible_groups"] = calibration.validation_metrics[
            "eligible_groups"
        ]
        row["selected_beta"] = selected_beta
        row["selected_fnr_limit"] = selected_fnr_limit
        row["fairness_applied"] = fairness_applied
        row["fairness_fallback_reason"] = fallback_reason
        row["fairness_method"] = fairness_method
        row["randomized_mixing_strength"] = randomized_gamma
        row["fairness_constraint_mode"] = fairness_constraint_mode
        row["fairness_security_bound"] = fairness_security_bound
        row["validation_fairness_loss_before"] = base_fairness_loss
        row["validation_fairness_loss_after"] = adjusted_fairness_loss
        row["class_threshold_calibration_applied"] = class_threshold_calibration[
            "applied"
        ]
        row["selected_high_probability_threshold"] = class_threshold_calibration[
            "high_threshold"
        ]
        row["selected_medium_probability_threshold"] = class_threshold_calibration[
            "medium_threshold"
        ]
        row.update(metadata)
    metrics = pd.DataFrame([base_metrics, fair_metrics])
    group_metrics = pd.concat([base_groups, fair_groups], ignore_index=True)
    for key, value in metadata.items():
        group_metrics[key] = value

    search = calibration.search_results.copy()
    tradeoff_rows = []
    for beta in fairness_settings.get("beta_values", [fairness_settings["beta"]]):
        selected = select_thresholds_from_search(
            search,
            beta=float(beta),
            fnr_limit=float(fairness_settings["fnr_limit"]),
        )
        adjusted = fairness_adjusted_prediction(
            base, test[group_column], selected.thresholds
        )
        row, _ = _evaluate(test, adjusted, f"beta={beta}", base_time, group_column)
        row.update(
            {
                "beta": float(beta),
                "validation_feasible": selected.feasible,
                "thresholds": format_thresholds(selected.thresholds),
                **metadata,
            }
        )
        tradeoff_rows.append(row)

    return FairnessExperimentResult(
        train=train,
        validation=validation,
        test=test,
        fitted_model=fitted,
        preprocessing_artifacts=artifacts,
        calibration=calibration,
        base_prediction=base,
        fair_prediction=fair,
        metrics=metrics,
        group_metrics=group_metrics,
        threshold_search=search,
        tradeoff=pd.DataFrame(tradeoff_rows),
        joint_calibration=joint_comparison,
        randomized_search=randomized_search,
        training_time_seconds=training_time,
        base_inference_time_seconds=base_time,
        fairness_time_seconds=fairness_time,
    )


def format_thresholds(thresholds):
    return ";".join(
        f"{key}={value:.6g}" for key, value in sorted(thresholds.items())
    )


def prediction_audit(result, columns, group_column):
    audit = result.test[columns].copy()
    audit["high_risk_probability"] = result.base_prediction.risk_score
    audit["risk_level_before_fairness"] = result.base_prediction.risk_level
    audit["risk_level_after_fairness"] = result.fair_prediction.risk_level
    audit["action_before_fairness"] = result.base_prediction.access_decision
    audit["action_after_fairness"] = result.fair_prediction.access_decision
    audit["group_threshold"] = (
        result.test[group_column].astype(str).map(result.calibration.thresholds)
    )
    audit["fairness_changed"] = (
        audit["risk_level_before_fairness"]
        != audit["risk_level_after_fairness"]
    )
    return audit


def serializable_threshold_search(result):
    search = result.threshold_search.copy()
    search["thresholds"] = search["thresholds"].map(format_thresholds)
    return search


def serializable_joint_calibration(result):
    comparison = result.joint_calibration.copy()
    if not comparison.empty:
        comparison["thresholds"] = comparison["thresholds"].map(format_thresholds)
    return comparison
