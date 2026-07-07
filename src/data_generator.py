from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.config import load_config, project_path


USER_TYPE_PARAMETERS = {
    "normal": {
        "role_probabilities": [0.50, 0.30, 0.15, 0.05],
        "risk_history_decay": 0.10,
        "time_activity_deviation": 0.12,
        "geo_mobility_anomaly": 0.08,
        "api_call_compliance": 0.95,
        "abnormal_request_ratio": 0.05,
        "network_fluctuation_entropy": 0.12,
    },
    "careless": {
        "role_probabilities": [0.35, 0.35, 0.20, 0.10],
        "risk_history_decay": 0.28,
        "time_activity_deviation": 0.38,
        "geo_mobility_anomaly": 0.24,
        "api_call_compliance": 0.76,
        "abnormal_request_ratio": 0.24,
        "network_fluctuation_entropy": 0.30,
    },
    "insider_threat": {
        "role_probabilities": [0.10, 0.25, 0.35, 0.30],
        "risk_history_decay": 0.48,
        "time_activity_deviation": 0.45,
        "geo_mobility_anomaly": 0.34,
        "api_call_compliance": 0.62,
        "abnormal_request_ratio": 0.38,
        "network_fluctuation_entropy": 0.42,
    },
    "compromised": {
        "role_probabilities": [0.30, 0.30, 0.25, 0.15],
        "risk_history_decay": 0.60,
        "time_activity_deviation": 0.76,
        "geo_mobility_anomaly": 0.78,
        "api_call_compliance": 0.28,
        "abnormal_request_ratio": 0.70,
        "network_fluctuation_entropy": 0.72,
    },
    "high_frequency_abnormal": {
        "role_probabilities": [0.25, 0.30, 0.25, 0.20],
        "risk_history_decay": 0.72,
        "time_activity_deviation": 0.64,
        "geo_mobility_anomaly": 0.58,
        "api_call_compliance": 0.36,
        "abnormal_request_ratio": 0.86,
        "network_fluctuation_entropy": 0.82,
    },
}

INDICATOR_COLUMNS = [
    "role_privilege_level",
    "risk_history_decay",
    "time_activity_deviation",
    "geo_mobility_anomaly",
    "api_call_compliance",
    "abnormal_request_ratio",
    "network_fluctuation_entropy",
]

RISK_WEIGHTS = {
    "role_privilege_level": 0.12,
    "risk_history_decay": 0.16,
    "time_activity_deviation": 0.13,
    "geo_mobility_anomaly": 0.14,
    "api_non_compliance": 0.15,
    "abnormal_request_ratio": 0.17,
    "network_fluctuation_entropy": 0.13,
}


@dataclass(frozen=True)
class GenerationSettings:
    num_users: int
    sessions_per_user: int
    requests_per_session: int
    start_time: datetime
    session_interval_hours: int
    request_interval_minutes: int
    user_types: tuple
    user_type_probabilities: tuple
    medium_threshold: float
    high_threshold: float


def _clip(value):
    return float(np.clip(value, 0.0, 1.0))


def _risk_label(score, medium_threshold, high_threshold):
    if score >= high_threshold:
        return "high"
    if score >= medium_threshold:
        return "medium"
    return "low"


def _calculate_true_risk_score(row):
    return _clip(
        RISK_WEIGHTS["role_privilege_level"] * (row["role_privilege_level"] / 3.0)
        + RISK_WEIGHTS["risk_history_decay"] * row["risk_history_decay"]
        + RISK_WEIGHTS["time_activity_deviation"] * row["time_activity_deviation"]
        + RISK_WEIGHTS["geo_mobility_anomaly"] * row["geo_mobility_anomaly"]
        + RISK_WEIGHTS["api_non_compliance"] * (1.0 - row["api_call_compliance"])
        + RISK_WEIGHTS["abnormal_request_ratio"] * row["abnormal_request_ratio"]
        + RISK_WEIGHTS["network_fluctuation_entropy"] * row["network_fluctuation_entropy"]
    )


def _settings_from_config(config):
    generation = config["data_generation"]
    probabilities = generation["user_type_probabilities"]
    if set(probabilities) != set(USER_TYPE_PARAMETERS):
        raise ValueError("Configured user types do not match generator parameters")
    if not np.isclose(sum(probabilities.values()), 1.0):
        raise ValueError("User type probabilities must sum to 1")

    return GenerationSettings(
        num_users=generation["num_users"],
        sessions_per_user=generation["sessions_per_user"],
        requests_per_session=generation["requests_per_session"],
        start_time=datetime.fromisoformat(generation["start_time"]),
        session_interval_hours=generation["session_interval_hours"],
        request_interval_minutes=generation["request_interval_minutes"],
        user_types=tuple(probabilities),
        user_type_probabilities=tuple(probabilities.values()),
        medium_threshold=config["risk_thresholds"]["medium"],
        high_threshold=config["risk_thresholds"]["high"],
    )


def generate_labeled_dataset(config=None):
    config = config or load_config()
    settings = _settings_from_config(config)
    rng = np.random.default_rng(config["random_seed"])
    rows = []

    for user_index in range(settings.num_users):
        user_id = f"user_{user_index:04d}"
        user_type = rng.choice(settings.user_types, p=settings.user_type_probabilities)
        fairness_group = rng.choice(["resident_group_a", "resident_group_b", "resident_group_c"])
        parameters = USER_TYPE_PARAMETERS[user_type]
        role_level = int(rng.choice([0, 1, 2, 3], p=parameters["role_probabilities"]))

        for session_index in range(settings.sessions_per_user):
            session_id = f"{user_id}_session_{session_index:03d}"
            session_progress = session_index / max(settings.sessions_per_user - 1, 1)

            # Insider behavior becomes riskier gradually, which supports later
            # continuous-risk and time-decay experiments.
            gradual_risk = 0.25 * session_progress if user_type == "insider_threat" else 0.0

            for request_index in range(settings.requests_per_session):
                timestamp = (
                    settings.start_time
                    + timedelta(hours=settings.session_interval_hours * session_index)
                    + timedelta(minutes=settings.request_interval_minutes * request_index)
                )
                row = {
                    "user_id": user_id,
                    "session_id": session_id,
                    "request_id": f"{session_id}_request_{request_index:03d}",
                    "timestamp": timestamp.isoformat(),
                    "user_type": user_type,
                    # Audit-only attribute: never included in INDICATOR_COLUMNS.
                    "fairness_group": fairness_group,
                    "role_privilege_level": role_level,
                    "risk_history_decay": _clip(
                        rng.normal(parameters["risk_history_decay"] + gradual_risk, 0.08)
                    ),
                    "time_activity_deviation": _clip(
                        rng.normal(parameters["time_activity_deviation"] + gradual_risk, 0.10)
                    ),
                    "geo_mobility_anomaly": _clip(
                        rng.normal(parameters["geo_mobility_anomaly"] + gradual_risk, 0.10)
                    ),
                    "api_call_compliance": _clip(
                        rng.normal(parameters["api_call_compliance"] - gradual_risk, 0.08)
                    ),
                    "abnormal_request_ratio": _clip(
                        rng.normal(parameters["abnormal_request_ratio"] + gradual_risk, 0.10)
                    ),
                    "network_fluctuation_entropy": _clip(
                        rng.normal(parameters["network_fluctuation_entropy"] + gradual_risk, 0.10)
                    ),
                }
                row["true_risk_score"] = _calculate_true_risk_score(row)
                row["true_risk_label"] = _risk_label(
                    row["true_risk_score"],
                    settings.medium_threshold,
                    settings.high_threshold,
                )
                rows.append(row)

    return pd.DataFrame(rows)


def summarize_dataset(df):
    user_type_counts = df["user_type"].value_counts().sort_index()
    label_counts = df["true_risk_label"].value_counts().reindex(["low", "medium", "high"], fill_value=0)
    summary_rows = []

    for value, count in user_type_counts.items():
        summary_rows.append(
            {"category": "user_type", "value": value, "count": count, "ratio": count / len(df)}
        )
    for value, count in label_counts.items():
        summary_rows.append(
            {"category": "true_risk_label", "value": value, "count": count, "ratio": count / len(df)}
        )
    return pd.DataFrame(summary_rows)


def save_labeled_dataset(config=None):
    config = config or load_config()
    generation = config["data_generation"]
    output_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    dataset = generate_labeled_dataset(config)
    summary = summarize_dataset(dataset)
    dataset_path = output_dir / generation["output_file"]
    summary_path = results_dir / generation["summary_file"]
    dataset.to_csv(dataset_path, index=False)
    summary.to_csv(summary_path, index=False)
    return dataset, summary, dataset_path, summary_path
