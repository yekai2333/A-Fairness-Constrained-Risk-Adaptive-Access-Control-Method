"""Security-constrained randomized Equalized-Odds post-processing."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import f1_score

from src.models import access_decisions


class ProbabilityScoreEstimator(BaseEstimator, ClassifierMixin):
    """A fitted-estimator adapter exposing precomputed high-risk scores."""

    def __init__(self):
        self.classes_ = np.asarray([0, 1])
        self.is_fitted_ = True

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        score = np.asarray(pd.DataFrame(X)["high_score"], dtype=float)
        score = np.clip(score, 0.0, 1.0)
        return np.column_stack([1.0 - score, score])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


@dataclass(frozen=True)
class RandomizedEOModel:
    optimizer: object
    mixing_strength: float
    random_seed: int
    applied: bool
    fallback_reason: str
    validation_metrics: dict
    search_results: pd.DataFrame


def _score_frame(probabilities):
    return pd.DataFrame(
        {"high_score": probabilities["high"].astype(float)},
        index=probabilities.index,
    )


def _soft_metrics(y_true, high_probability, groups):
    labels = pd.Series(y_true)
    if pd.api.types.is_numeric_dtype(labels) or pd.api.types.is_bool_dtype(labels):
        y = labels.astype(int).eq(1).to_numpy()
    else:
        y = labels.eq("high").to_numpy()
    p = np.asarray(high_probability, dtype=float)
    group_values = pd.Series(groups).astype(str).to_numpy()
    fprs = []
    fnrs = []
    for group in sorted(set(group_values)):
        mask = group_values == group
        positives = mask & y
        negatives = mask & ~y
        if positives.any():
            fnrs.append(float(np.mean(1.0 - p[positives])))
        if negatives.any():
            fprs.append(float(np.mean(p[negatives])))
    delta_fpr = max(fprs) - min(fprs) if len(fprs) >= 2 else np.nan
    delta_fnr = max(fnrs) - min(fnrs) if len(fnrs) >= 2 else np.nan
    fairness_loss = (
        delta_fpr + delta_fnr
        if np.isfinite(delta_fpr) and np.isfinite(delta_fnr)
        else np.nan
    )
    global_fnr = float(np.mean(1.0 - p[y])) if y.any() else 0.0
    return {
        "delta_fpr": delta_fpr,
        "delta_fnr": delta_fnr,
        "fairness_loss": fairness_loss,
        "high_risk_fnr": global_fnr,
    }


def _full_labels(probabilities, high_decision):
    labels = probabilities[["low", "medium"]].idxmax(axis=1)
    labels.loc[np.asarray(high_decision, dtype=bool)] = "high"
    labels.name = "predicted_risk_label"
    return labels


def fit_security_constrained_randomized_eo(
    base_prediction,
    y_true,
    groups,
    *,
    fnr_limit,
    max_macro_f1_drop,
    minimum_fairness_improvement,
    adaptive_rescue_enabled,
    relative_fnr_tolerance,
    rescue_max_macro_f1_drop,
    gamma_values,
    grid_size,
    random_seed,
    selection_fairness_weight=0.5,
    selection_fnr_weight=0.5,
):
    binary_y = pd.Series(y_true, index=base_prediction.risk_score.index).eq(
        "high"
    ).astype(int)
    group_values = pd.Series(
        groups, index=base_prediction.risk_score.index
    ).astype(str)
    optimizer = ThresholdOptimizer(
        estimator=ProbabilityScoreEstimator(),
        constraints="equalized_odds",
        objective="balanced_accuracy_score",
        prefit=True,
        predict_method="predict_proba",
        grid_size=int(grid_size),
    )
    score_frame = _score_frame(base_prediction.class_probabilities)
    try:
        optimizer.fit(
            score_frame,
            binary_y,
            sensitive_features=group_values,
        )
    except ValueError as error:
        return RandomizedEOModel(
            optimizer=None,
            mixing_strength=0.0,
            random_seed=int(random_seed),
            applied=False,
            fallback_reason=f"optimizer_not_applicable:{error}",
            validation_metrics={},
            search_results=pd.DataFrame(),
        )

    eo_probability = optimizer._pmf_predict(
        score_frame,
        sensitive_features=group_values,
    )[:, 1]
    base_high = base_prediction.risk_level.eq("high").astype(float).to_numpy()
    base_soft = _soft_metrics(binary_y, base_high, group_values)
    base_f1 = float(
        f1_score(
            y_true,
            base_prediction.risk_level,
            average="macro",
            zero_division=0,
        )
    )
    uniform = np.random.default_rng(int(random_seed)).random(len(binary_y))
    rows = []
    for gamma in gamma_values:
        gamma = float(gamma)
        mixed_probability = (1.0 - gamma) * base_high + gamma * eo_probability
        soft = _soft_metrics(binary_y, mixed_probability, group_values)
        hard_high = uniform < mixed_probability
        labels = _full_labels(
            base_prediction.class_probabilities,
            hard_high,
        )
        macro_f1 = float(
            f1_score(y_true, labels, average="macro", zero_division=0)
        )
        fair_ok = (
            np.isfinite(soft["fairness_loss"])
            and np.isfinite(base_soft["fairness_loss"])
            and soft["fairness_loss"]
            <= base_soft["fairness_loss"] - minimum_fairness_improvement
        )
        security_ok = soft["high_risk_fnr"] <= float(fnr_limit)
        performance_ok = macro_f1 >= base_f1 - float(max_macro_f1_drop)
        rows.append(
            {
                **soft,
                "gamma": gamma,
                "macro_f1": macro_f1,
                "selection_utility": (
                    macro_f1
                    - float(selection_fairness_weight) * soft["fairness_loss"]
                    - float(selection_fnr_weight) * soft["high_risk_fnr"]
                ),
                "fairness_ok": fair_ok,
                "security_ok": security_ok,
                "performance_ok": performance_ok,
                "eligible": fair_ok and security_ok and performance_ok,
            }
        )
    search = pd.DataFrame(rows)
    eligible = search[search["eligible"]]
    constraint_mode = "strict_absolute_fnr"
    security_bound = float(fnr_limit)
    if eligible.empty and adaptive_rescue_enabled:
        security_bound = max(
            float(fnr_limit),
            float(base_soft["high_risk_fnr"]) + float(relative_fnr_tolerance),
        )
        search["adaptive_security_ok"] = (
            search["high_risk_fnr"] <= security_bound
        )
        search["adaptive_performance_ok"] = (
            search["macro_f1"]
            >= base_f1 - float(rescue_max_macro_f1_drop)
        )
        search["adaptive_eligible"] = (
            search["fairness_ok"]
            & search["adaptive_security_ok"]
            & search["adaptive_performance_ok"]
        )
        eligible = search[search["adaptive_eligible"]]
        if not eligible.empty:
            constraint_mode = "adaptive_relative_fnr"
    if eligible.empty:
        failures = []
        if not search["fairness_ok"].any():
            failures.append("fairness_not_improved")
        if not search["security_ok"].any():
            failures.append("fnr_limit_exceeded")
        if not search["performance_ok"].any():
            failures.append("macro_f1_drop_exceeded")
        return RandomizedEOModel(
            optimizer=optimizer,
            mixing_strength=0.0,
            random_seed=int(random_seed),
            applied=False,
            fallback_reason="|".join(failures) or "no_jointly_feasible_gamma",
            validation_metrics={
                "base_macro_f1": base_f1,
                "base_fairness_loss": base_soft["fairness_loss"],
                "base_high_risk_fnr": base_soft["high_risk_fnr"],
                "security_bound": security_bound,
                "constraint_mode": "fallback",
            },
            search_results=search.copy(),
        )
    # Select the strongest validation-supported security/utility/fairness
    # trade-off rather than mechanically taking the smallest intervention.
    selected = eligible.sort_values(
        ["selection_utility", "macro_f1", "fairness_loss", "high_risk_fnr", "gamma"],
        ascending=[False, False, True, True, True],
    ).iloc[0]
    return RandomizedEOModel(
        optimizer=optimizer,
        mixing_strength=float(selected["gamma"]),
        random_seed=int(random_seed),
        applied=True,
        fallback_reason=(
            "applied"
            if constraint_mode == "strict_absolute_fnr"
            else "applied_adaptive_rescue"
        ),
        validation_metrics={
            **selected.to_dict(),
            "base_macro_f1": base_f1,
            "base_fairness_loss": base_soft["fairness_loss"],
            "base_high_risk_fnr": base_soft["high_risk_fnr"],
            "security_bound": security_bound,
            "constraint_mode": constraint_mode,
        },
        search_results=search.copy(),
    )


def apply_randomized_eo(model, base_prediction, groups):
    if not model.applied:
        return base_prediction
    score_frame = _score_frame(base_prediction.class_probabilities)
    group_values = pd.Series(
        groups, index=base_prediction.risk_score.index
    ).astype(str)
    eo_probability = model.optimizer._pmf_predict(
        score_frame,
        sensitive_features=group_values,
    )[:, 1]
    base_high = base_prediction.risk_level.eq("high").astype(float).to_numpy()
    mixed_probability = (
        (1.0 - model.mixing_strength) * base_high
        + model.mixing_strength * eo_probability
    )
    uniform = np.random.default_rng(model.random_seed).random(
        len(mixed_probability)
    )
    labels = _full_labels(
        base_prediction.class_probabilities,
        uniform < mixed_probability,
    )
    return type(base_prediction)(
        base_prediction.risk_score,
        labels,
        access_decisions(labels),
        base_prediction.class_probabilities,
    )
