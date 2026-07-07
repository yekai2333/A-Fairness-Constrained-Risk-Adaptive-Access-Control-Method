import pandas as pd

from src.data_generator import INDICATOR_COLUMNS
from src.fuzzy_sets import build_it2fs_matrix
from src.topsis import apply_time_decay


EPSILON = 1e-8


def calculate_it2fs_attribute_contributions(df, fitted_model, config):
    feature_matrix = apply_time_decay(
        df[INDICATOR_COLUMNS],
        timestamps=df["timestamp"],
        decay_lambda=config["model"]["time_decay_lambda"],
    )
    membership = build_it2fs_matrix(feature_matrix, config)
    weights = fitted_model.weights.reindex(INDICATOR_COLUMNS)
    weighted_lower = membership.lower[INDICATOR_COLUMNS].mul(weights, axis=1)
    weighted_upper = membership.upper[INDICATOR_COLUMNS].mul(weights, axis=1)
    ideal_worst = pd.Series(fitted_model.reference.ideal_worst, index=INDICATOR_COLUMNS)
    ideal_best = pd.Series(fitted_model.reference.ideal_best, index=INDICATOR_COLUMNS)

    distance_from_worst_sq = weighted_lower.sub(ideal_worst, axis=1).pow(2)
    distance_from_best_sq = weighted_upper.sub(ideal_best, axis=1).pow(2)
    risk_evidence_share = distance_from_worst_sq.div(
        distance_from_worst_sq.sum(axis=1) + EPSILON,
        axis=0,
    )
    best_distance_share = distance_from_best_sq.div(
        distance_from_best_sq.sum(axis=1) + EPSILON,
        axis=0,
    )
    return {
        "decayed_features": feature_matrix,
        "membership_lower": membership.lower,
        "membership_upper": membership.upper,
        "fou_width": membership.fou_width,
        "distance_from_worst_sq": distance_from_worst_sq,
        "distance_from_best_sq": distance_from_best_sq,
        "risk_evidence_share": risk_evidence_share,
        "best_distance_share": best_distance_share,
        "weights": weights,
    }


def summarize_attribute_importance(contributions, high_risk_mask):
    rows = []
    for indicator in INDICATOR_COLUMNS:
        rows.append(
            {
                "indicator": indicator,
                "critic_weight": float(contributions["weights"][indicator]),
                "mean_risk_evidence_share_all": float(
                    contributions["risk_evidence_share"][indicator].mean()
                ),
                "mean_risk_evidence_share_high": float(
                    contributions["risk_evidence_share"].loc[high_risk_mask, indicator].mean()
                ),
                "mean_best_distance_share_high": float(
                    contributions["best_distance_share"].loc[high_risk_mask, indicator].mean()
                ),
                "mean_fou_width_high": float(
                    contributions["fou_width"].loc[high_risk_mask, indicator].mean()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        "mean_risk_evidence_share_high",
        ascending=False,
    )
