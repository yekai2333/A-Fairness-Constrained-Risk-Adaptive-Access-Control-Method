import numpy as np
import pandas as pd

from src.data_generator import INDICATOR_COLUMNS


EPSILON = 1e-8


def calculate_critic_weights(feature_matrix, indicators=None):
    indicators = indicators or INDICATOR_COLUMNS
    matrix = feature_matrix[indicators].astype(float)
    standard_deviations = matrix.std(ddof=1).to_numpy()
    correlation_matrix = matrix.corr().fillna(0.0).to_numpy()
    conflict = np.sum(1.0 - np.abs(correlation_matrix), axis=1)
    information_amount = standard_deviations * conflict

    if np.sum(information_amount) <= EPSILON:
        weights = np.full(len(indicators), 1.0 / len(indicators))
    else:
        weights = information_amount / np.sum(information_amount)
    return pd.Series(weights, index=indicators, name="critic_weight")


def constrain_weights(weights, max_weight):
    if max_weight <= 0:
        raise ValueError("max_weight must be positive")
    if max_weight * len(weights) < 1.0 - EPSILON:
        raise ValueError("max_weight is too small to allocate weights that sum to one")

    constrained = weights.astype(float).copy()
    active = pd.Series(True, index=constrained.index)
    remaining_total = 1.0

    while active.any():
        active_weights = constrained[active]
        active_total = active_weights.sum()
        # A constant indicator legitimately receives zero raw CRITIC weight.
        # After other indicators hit the cap, the remaining mass still has to
        # be allocated; dividing an all-zero active set would otherwise create
        # NaN weights and invalidate every TOPSIS score.
        if active_total <= EPSILON:
            scaled = pd.Series(
                remaining_total / len(active_weights),
                index=active_weights.index,
            )
        else:
            scaled = active_weights / active_total * remaining_total
        over_limit = scaled > max_weight + EPSILON
        if not over_limit.any():
            constrained.loc[active] = scaled
            break
        saturated_index = scaled[over_limit].index
        constrained.loc[saturated_index] = max_weight
        active.loc[saturated_index] = False
        remaining_total = 1.0 - constrained[~active].sum()
    return constrained / constrained.sum()


def blend_with_equal_weights(weights, critic_ratio):
    if not 0.0 <= critic_ratio <= 1.0:
        raise ValueError("critic_ratio must be between 0 and 1")
    equal_weights = pd.Series(1.0 / len(weights), index=weights.index)
    blended = critic_ratio * weights + (1.0 - critic_ratio) * equal_weights
    return blended / blended.sum()


def apply_weight_strategy(
    weights,
    strategy="raw",
    max_weight=0.25,
    critic_ratio=0.50,
):
    if strategy == "raw":
        return weights / weights.sum()
    if strategy == "constrained":
        return constrain_weights(weights, max_weight)
    if strategy == "blended":
        return blend_with_equal_weights(weights, critic_ratio)
    if strategy == "constrained_blended":
        constrained = constrain_weights(weights, max_weight)
        return blend_with_equal_weights(constrained, critic_ratio)
    raise ValueError(f"Unsupported CRITIC weight strategy: {strategy}")
