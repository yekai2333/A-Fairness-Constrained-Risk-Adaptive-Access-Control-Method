from dataclasses import dataclass

import pandas as pd

from src.config import load_config
from src.critic import apply_weight_strategy, calculate_critic_weights
from src.data_generator import INDICATOR_COLUMNS
from src.fuzzy_sets import build_it2fs_matrix, build_t1fs_matrix
from src.topsis import (
    apply_time_decay,
    calculate_it2fs_topsis_risk,
    calculate_topsis_risk,
    fit_it2fs_topsis_reference,
    fit_topsis_reference,
)


@dataclass(frozen=True)
class RiskModelResult:
    risk_score: pd.Series
    risk_level: pd.Series
    access_decision: pd.Series
    weights: pd.Series
    distance_to_best: pd.Series
    distance_to_worst: pd.Series
    fou_width: pd.DataFrame = None


@dataclass(frozen=True)
class FittedTopsisModel:
    fuzzy_mode: str
    use_time_decay: bool
    weights: pd.Series
    reference: object
    weight_strategy: str


def classify_risk_scores(risk_scores, config=None, thresholds=None):
    config = config or load_config()
    thresholds = thresholds or config["risk_thresholds"]
    medium_threshold = thresholds["medium"]
    high_threshold = thresholds["high"]

    levels = pd.Series("low", index=risk_scores.index, name="predicted_risk_label")
    levels.loc[risk_scores >= medium_threshold] = "medium"
    levels.loc[risk_scores >= high_threshold] = "high"
    return levels


def access_decisions(risk_levels):
    decisions = risk_levels.map(
        {
            "low": "permit",
            "medium": "restrict",
            "high": "deny",
        }
    )
    decisions.name = "access_decision"
    return decisions


def _model_matrix(df, fuzzy_mode, use_time_decay, config):
    feature_matrix = df[INDICATOR_COLUMNS].copy()
    if use_time_decay:
        feature_matrix = apply_time_decay(
            feature_matrix,
            timestamps=df["timestamp"],
            decay_lambda=config["model"]["time_decay_lambda"],
        )

    if fuzzy_mode == "none":
        return feature_matrix, None
    if fuzzy_mode == "t1fs":
        return build_t1fs_matrix(feature_matrix, config), None
    if fuzzy_mode == "it2fs":
        membership = build_it2fs_matrix(feature_matrix, config)
        return membership.midpoint, membership
    raise ValueError(f"Unsupported fuzzy mode: {fuzzy_mode}")


def fit_topsis_model(
    df,
    fuzzy_mode="none",
    use_critic=True,
    use_time_decay=True,
    weight_strategy="raw",
    config=None,
):
    config = config or load_config()
    model_matrix, membership = _model_matrix(df, fuzzy_mode, use_time_decay, config)
    if use_critic:
        weights = calculate_critic_weights(model_matrix)
        diagnostics = config.get("critic_diagnostics", {})
        weights = apply_weight_strategy(
            weights,
            strategy=weight_strategy,
            max_weight=diagnostics.get("constrained_max_weight", 0.25),
            critic_ratio=diagnostics.get("blended_critic_ratio", 0.50),
        )
    else:
        weights = pd.Series(1.0 / len(INDICATOR_COLUMNS), index=INDICATOR_COLUMNS)

    if fuzzy_mode == "it2fs":
        reference = fit_it2fs_topsis_reference(membership, weights)
    else:
        reference = fit_topsis_reference(model_matrix, weights)
    return FittedTopsisModel(
        fuzzy_mode=fuzzy_mode,
        use_time_decay=use_time_decay,
        weights=weights,
        reference=reference,
        weight_strategy=weight_strategy,
    )


def predict_topsis_model(df, fitted_model, config=None):
    config = config or load_config()
    model_matrix, membership = _model_matrix(
        df,
        fitted_model.fuzzy_mode,
        fitted_model.use_time_decay,
        config,
    )
    if fitted_model.fuzzy_mode == "it2fs":
        topsis_result = calculate_it2fs_topsis_risk(
            membership,
            fitted_model.weights,
            reference=fitted_model.reference,
        )
        fou_width = membership.fou_width
    else:
        topsis_result = calculate_topsis_risk(
            model_matrix,
            fitted_model.weights,
            reference=fitted_model.reference,
        )
        fou_width = None

    risk_level = classify_risk_scores(topsis_result.risk_score, config)
    return RiskModelResult(
        risk_score=topsis_result.risk_score,
        risk_level=risk_level,
        access_decision=access_decisions(risk_level),
        weights=fitted_model.weights,
        distance_to_best=topsis_result.distance_to_best,
        distance_to_worst=topsis_result.distance_to_worst,
        fou_width=fou_width,
    )


def run_topsis_model(df, fuzzy_mode="none", use_critic=True, use_time_decay=True, config=None):
    config = config or load_config()
    fitted_model = fit_topsis_model(
        df,
        fuzzy_mode=fuzzy_mode,
        use_critic=use_critic,
        use_time_decay=use_time_decay,
        config=config,
    )
    return predict_topsis_model(df, fitted_model, config)


def run_proposed_model(df, config=None):
    return run_topsis_model(
        df,
        fuzzy_mode="it2fs",
        use_critic=True,
        use_time_decay=True,
        config=config,
    )
