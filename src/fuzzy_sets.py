from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import load_config
from src.data_generator import INDICATOR_COLUMNS


EPSILON = 1e-8

GAUSSIAN_INDICATORS = {
    "time_activity_deviation",
    "network_fluctuation_entropy",
}
TRIANGULAR_INDICATORS = {
    "risk_history_decay",
    "api_call_compliance",
}
TRAPEZOIDAL_INDICATORS = {
    "role_privilege_level",
    "geo_mobility_anomaly",
    "abnormal_request_ratio",
}


@dataclass(frozen=True)
class IT2FSMembership:
    lower: pd.DataFrame
    upper: pd.DataFrame

    @property
    def midpoint(self):
        return (self.lower + self.upper) / 2.0

    @property
    def fou_width(self):
        return self.upper - self.lower


def gaussian_membership(values, center, sigma):
    values = np.asarray(values, dtype=float)
    return np.exp(-((values - center) ** 2) / (2.0 * sigma**2 + EPSILON))


def triangular_membership(values, a, b, c):
    values = np.asarray(values, dtype=float)
    left = (values - a) / (b - a + EPSILON)
    right = (c - values) / (c - b + EPSILON)
    membership = np.minimum(left, right)
    membership = np.where(np.isclose(b, c), left, membership)
    membership = np.where(np.isclose(a, b), right, membership)
    membership = np.where(np.isclose(values, b), 1.0, membership)
    return np.clip(membership, 0.0, 1.0)


def trapezoidal_membership(values, a, b, c, d):
    values = np.asarray(values, dtype=float)
    rising = (values - a) / (b - a + EPSILON)
    falling = (d - values) / (d - c + EPSILON)
    membership = np.minimum(np.minimum(rising, 1.0), falling)
    membership = np.where((values >= b) & (values <= c), 1.0, membership)
    membership = np.where(np.isclose(c, d) & (values >= c), 1.0, membership)
    return np.clip(membership, 0.0, 1.0)


def _membership_for_indicator(values, indicator, mode, parameters):
    if indicator in GAUSSIAN_INDICATORS:
        gaussian = parameters["gaussian"]
        sigma_key = {
            "t1": "t1_sigma",
            "it2_lower": "it2_lower_sigma",
            "it2_upper": "it2_upper_sigma",
        }[mode]
        return gaussian_membership(values, gaussian["center"], gaussian[sigma_key])

    if indicator in TRIANGULAR_INDICATORS:
        return triangular_membership(values, *parameters["triangular"][mode])

    if indicator in TRAPEZOIDAL_INDICATORS:
        return trapezoidal_membership(values, *parameters["trapezoidal"][mode])

    raise ValueError(f"No fuzzy membership mapping for indicator: {indicator}")


def build_t1fs_matrix(df, config=None):
    config = config or load_config()
    parameters = config["model"]["fuzzy_sets"]
    matrix = pd.DataFrame(index=df.index)
    for indicator in INDICATOR_COLUMNS:
        matrix[indicator] = _membership_for_indicator(
            df[indicator].to_numpy(),
            indicator,
            mode="t1",
            parameters=parameters,
        )
    return matrix


def build_it2fs_matrix(df, config=None):
    config = config or load_config()
    parameters = config["model"]["fuzzy_sets"]
    lower = pd.DataFrame(index=df.index)
    upper = pd.DataFrame(index=df.index)

    for indicator in INDICATOR_COLUMNS:
        lower_values = _membership_for_indicator(
            df[indicator].to_numpy(),
            indicator,
            mode="it2_lower",
            parameters=parameters,
        )
        upper_values = _membership_for_indicator(
            df[indicator].to_numpy(),
            indicator,
            mode="it2_upper",
            parameters=parameters,
        )
        lower[indicator] = np.minimum(lower_values, upper_values)
        upper[indicator] = np.maximum(lower_values, upper_values)

    return IT2FSMembership(lower=lower, upper=upper)

