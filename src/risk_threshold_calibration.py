"""Validation-only threshold calibration for continuous risk baselines."""

import numpy as np
import pandas as pd


LABEL_RANK = {"low": 0, "medium": 1, "high": 2}


def _macro_f1_from_confusion(confusion):
    f1_values = []
    for label in range(3):
        true_positive = confusion[label, label]
        false_positive = confusion[:, label].sum() - true_positive
        false_negative = confusion[label, :].sum() - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        f1_values.append(
            0.0 if denominator == 0 else 2.0 * true_positive / denominator
        )
    return float(np.mean(f1_values))


def calibrate_risk_thresholds(
    risk_scores,
    labels,
    config,
    medium_candidates,
    high_candidates,
    fnr_limit,
    enforce_fnr_limit=False,
):
    rows = []
    score_values = np.asarray(risk_scores, dtype=float)
    label_values = pd.Series(labels).astype(str).map(LABEL_RANK).to_numpy()
    if np.isnan(label_values).any():
        raise ValueError("Risk threshold calibration received an unknown label")
    label_values = label_values.astype(np.int8)
    high_mask = label_values == LABEL_RANK["high"]
    for medium in medium_candidates:
        for high in high_candidates:
            if float(medium) >= float(high):
                continue
            prediction = (
                (score_values >= float(medium)).astype(np.int8)
                + (score_values >= float(high)).astype(np.int8)
            )
            confusion = np.bincount(
                label_values * 3 + prediction,
                minlength=9,
            ).reshape(3, 3)
            high_fnr = (
                float(np.mean(prediction[high_mask] != LABEL_RANK["high"]))
                if high_mask.any()
                else 0.0
            )
            rows.append(
                {
                    "medium_threshold": float(medium),
                    "high_threshold": float(high),
                    "f1_macro": _macro_f1_from_confusion(confusion),
                    "high_risk_fnr": high_fnr,
                }
            )
    search = pd.DataFrame(rows)
    feasible = search[search["high_risk_fnr"] <= float(fnr_limit)]
    pool = (
        feasible
        if enforce_fnr_limit and not feasible.empty
        else search
    )
    selected = pool.sort_values(
        ["f1_macro", "high_risk_fnr"],
        ascending=[False, True],
    ).iloc[0]
    return (
        {
            "medium": float(selected["medium_threshold"]),
            "high": float(selected["high_threshold"]),
        },
        search,
        bool(selected["high_risk_fnr"] <= float(fnr_limit)),
    )
