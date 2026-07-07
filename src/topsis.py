from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data_generator import INDICATOR_COLUMNS
from src.fuzzy_sets import IT2FSMembership


EPSILON = 1e-8


@dataclass(frozen=True)
class TopsisResult:
    risk_score: pd.Series
    distance_to_best: pd.Series
    distance_to_worst: pd.Series


@dataclass(frozen=True)
class TopsisReference:
    ideal_best: np.ndarray
    ideal_worst: np.ndarray


def time_decay_factors(timestamps, decay_lambda):
    parsed_timestamps = pd.to_datetime(timestamps)
    latest_timestamp = parsed_timestamps.max()
    age_days = (latest_timestamp - parsed_timestamps).dt.total_seconds() / (24.0 * 60.0 * 60.0)
    return np.exp(-decay_lambda * age_days)


def apply_time_decay(
    feature_matrix,
    timestamps,
    decay_lambda,
    decayed_indicators=("risk_history_decay",),
):
    decay = time_decay_factors(timestamps, decay_lambda)
    decayed = feature_matrix.copy()
    for indicator in decayed_indicators:
        if indicator not in decayed:
            raise ValueError(f"Cannot apply time decay to missing indicator: {indicator}")
        decayed[indicator] = decayed[indicator].to_numpy() * decay.to_numpy()
    return decayed


def fit_topsis_reference(feature_matrix, weights, indicators=None):
    indicators = indicators or INDICATOR_COLUMNS
    matrix = feature_matrix[indicators].astype(float)
    weight_vector = weights.reindex(indicators).to_numpy()
    weighted = matrix.to_numpy() * weight_vector
    return TopsisReference(
        ideal_best=np.max(weighted, axis=0),
        ideal_worst=np.min(weighted, axis=0),
    )


def calculate_topsis_risk(feature_matrix, weights, indicators=None, reference=None):
    indicators = indicators or INDICATOR_COLUMNS
    matrix = feature_matrix[indicators].astype(float)
    weight_vector = weights.reindex(indicators).to_numpy()
    weighted = matrix.to_numpy() * weight_vector
    reference = reference or fit_topsis_reference(matrix, weights, indicators)
    distance_to_best = np.sqrt(np.sum((weighted - reference.ideal_best) ** 2, axis=1))
    distance_to_worst = np.sqrt(np.sum((weighted - reference.ideal_worst) ** 2, axis=1))
    risk_score = distance_to_worst / (distance_to_best + distance_to_worst + EPSILON)
    return TopsisResult(
        risk_score=pd.Series(risk_score, index=matrix.index, name="risk_score"),
        distance_to_best=pd.Series(distance_to_best, index=matrix.index, name="distance_to_best"),
        distance_to_worst=pd.Series(distance_to_worst, index=matrix.index, name="distance_to_worst"),
    )


def fit_it2fs_topsis_reference(membership, weights, indicators=None):
    indicators = indicators or INDICATOR_COLUMNS
    if not isinstance(membership, IT2FSMembership):
        raise TypeError("membership must be an IT2FSMembership instance")

    lower = membership.lower[indicators].astype(float).to_numpy()
    upper = membership.upper[indicators].astype(float).to_numpy()
    weight_vector = weights.reindex(indicators).to_numpy()
    weighted_lower = lower * weight_vector
    weighted_upper = upper * weight_vector
    return TopsisReference(
        ideal_best=np.max(weighted_upper, axis=0),
        ideal_worst=np.min(weighted_lower, axis=0),
    )


def calculate_it2fs_topsis_risk(membership, weights, indicators=None, reference=None):
    indicators = indicators or INDICATOR_COLUMNS
    if not isinstance(membership, IT2FSMembership):
        raise TypeError("membership must be an IT2FSMembership instance")

    lower = membership.lower[indicators].astype(float).to_numpy()
    upper = membership.upper[indicators].astype(float).to_numpy()
    weight_vector = weights.reindex(indicators).to_numpy()
    weighted_lower = lower * weight_vector
    weighted_upper = upper * weight_vector
    reference = reference or fit_it2fs_topsis_reference(membership, weights, indicators)
    distance_to_best = np.sqrt(np.sum((weighted_upper - reference.ideal_best) ** 2, axis=1))
    distance_to_worst = np.sqrt(np.sum((weighted_lower - reference.ideal_worst) ** 2, axis=1))
    risk_score = distance_to_worst / (distance_to_best + distance_to_worst + EPSILON)
    return TopsisResult(
        risk_score=pd.Series(risk_score, index=membership.lower.index, name="risk_score"),
        distance_to_best=pd.Series(
            distance_to_best,
            index=membership.lower.index,
            name="distance_to_best",
        ),
        distance_to_worst=pd.Series(
            distance_to_worst,
            index=membership.lower.index,
            name="distance_to_worst",
        ),
    )
