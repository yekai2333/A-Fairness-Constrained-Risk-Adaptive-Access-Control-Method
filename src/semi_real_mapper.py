from collections import Counter, defaultdict, deque

import numpy as np
import pandas as pd

from src.data_generator import INDICATOR_COLUMNS


SEVERITY_LABELS = {
    "Low": "low",
    "Medium": "medium",
    "High": "high",
}
SEVERITY_SCORES = {
    "Low": 0.20,
    "Medium": 0.60,
    "High": 0.90,
}
NETWORK_SEGMENT_RISK = {
    "Segment A": 0.25,
    "Segment B": 0.50,
    "Segment C": 0.75,
}
COMPLIANT_PROTOCOLS = {
    "DNS": {"UDP", "TCP"},
    "HTTP": {"TCP"},
    "FTP": {"TCP"},
}


def _normalized_packet_entropy(packet_lengths, segments, window_size, bins):
    bin_edges = np.linspace(64.0, 1500.0, bins + 1)
    histories = defaultdict(lambda: deque(maxlen=window_size))
    entropy_values = []
    for packet_length, segment in zip(packet_lengths, segments):
        length_bin = int(np.clip(np.digitize(packet_length, bin_edges) - 1, 0, bins - 1))
        history = histories[segment]
        history.append(length_bin)
        counts = np.asarray(list(Counter(history).values()), dtype=float)
        probabilities = counts / counts.sum()
        entropy = -np.sum(probabilities * np.log2(probabilities))
        entropy_values.append(entropy / np.log2(bins))
    return np.asarray(entropy_values)


def _time_activity_deviation(timestamps):
    hours = timestamps.dt.hour + timestamps.dt.minute / 60.0
    distance = np.where(
        (hours >= 9.0) & (hours < 18.0),
        0.0,
        np.minimum(np.abs(hours - 9.0), np.abs(hours - 18.0)),
    )
    return np.clip(distance / 9.0, 0.0, 1.0)


def _protocol_compliance(traffic_types, protocols):
    return np.asarray(
        [
            1.0 if protocol in COMPLIANT_PROTOCOLS.get(traffic_type, set()) else 0.20
            for traffic_type, protocol in zip(traffic_types, protocols)
        ]
    )


def map_cybersecurity_attacks(raw_df, config):
    settings = config["semi_real_experiment"]
    required_columns = {
        "Timestamp",
        "User Information",
        "Network Segment",
        "Geo-location Data",
        "Traffic Type",
        "Protocol",
        "Packet Length",
        "Anomaly Scores",
        "Severity Level",
        "Attack Type",
    }
    missing_columns = sorted(required_columns - set(raw_df.columns))
    if missing_columns:
        raise ValueError(f"Missing semi-real source columns: {missing_columns}")

    mapped = raw_df.copy()
    mapped["Timestamp"] = pd.to_datetime(mapped["Timestamp"], errors="raise")
    mapped["_source_row"] = np.arange(len(mapped))
    mapped = mapped.sort_values(["Timestamp", "_source_row"]).reset_index(drop=True)
    mapped["user_id"] = pd.factorize(mapped["User Information"], sort=True)[0]
    mapped["user_id"] = mapped["user_id"].map(lambda value: f"semi_user_{value:05d}")
    mapped["session_id"] = (
        mapped["user_id"] + "_day_" + mapped["Timestamp"].dt.strftime("%Y%m%d")
    )
    mapped["request_id"] = mapped["_source_row"].map(lambda value: f"semi_request_{value:05d}")
    mapped["timestamp"] = mapped["Timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    mapped["user_type"] = mapped["Attack Type"].str.lower()

    mapped["role_privilege_level"] = (
        mapped["Network Segment"].map(NETWORK_SEGMENT_RISK).fillna(0.50)
    )
    anomaly_scores = pd.to_numeric(mapped["Anomaly Scores"], errors="coerce").fillna(50.0)
    anomaly_scores = anomaly_scores.clip(0.0, 100.0) / 100.0
    user_history = mapped.assign(_anomaly=anomaly_scores).groupby("user_id")["_anomaly"].transform(
        lambda values: values.shift().ewm(alpha=settings["history_ewm_alpha"], adjust=False).mean()
    )
    global_prior_history = anomaly_scores.shift().expanding().mean().fillna(0.50)
    mapped["risk_history_decay"] = user_history.fillna(global_prior_history)
    mapped["time_activity_deviation"] = _time_activity_deviation(mapped["Timestamp"])
    previous_location = mapped.groupby("user_id")["Geo-location Data"].shift()
    mapped["geo_mobility_anomaly"] = (
        previous_location.notna() & previous_location.ne(mapped["Geo-location Data"])
    ).astype(float)
    mapped["api_call_compliance"] = _protocol_compliance(
        mapped["Traffic Type"],
        mapped["Protocol"],
    )
    mapped["abnormal_request_ratio"] = anomaly_scores
    mapped["network_fluctuation_entropy"] = _normalized_packet_entropy(
        pd.to_numeric(mapped["Packet Length"], errors="coerce").fillna(782.0),
        mapped["Network Segment"].fillna("Unknown"),
        window_size=settings["network_entropy_window"],
        bins=settings["network_entropy_bins"],
    )
    mapped["true_risk_score"] = mapped["Severity Level"].map(SEVERITY_SCORES)
    mapped["true_risk_label"] = mapped["Severity Level"].map(SEVERITY_LABELS)
    if mapped["true_risk_label"].isna().any():
        raise ValueError("Unknown Severity Level detected in semi-real source")

    output_columns = [
        "user_id",
        "session_id",
        "request_id",
        "timestamp",
        "user_type",
        *INDICATOR_COLUMNS,
        "true_risk_score",
        "true_risk_label",
        "Network Segment",
        "Traffic Type",
        "Protocol",
        "Severity Level",
    ]
    return mapped[output_columns]


def summarize_mapping(mapped_df):
    rows = [
        {"category": "dataset", "value": "requests", "count": len(mapped_df), "ratio": 1.0},
        {
            "category": "dataset",
            "value": "users",
            "count": mapped_df["user_id"].nunique(),
            "ratio": mapped_df["user_id"].nunique() / len(mapped_df),
        },
        {
            "category": "dataset",
            "value": "sessions",
            "count": mapped_df["session_id"].nunique(),
            "ratio": mapped_df["session_id"].nunique() / len(mapped_df),
        },
    ]
    for label, count in mapped_df["true_risk_label"].value_counts().sort_index().items():
        rows.append(
            {
                "category": "true_risk_label",
                "value": label,
                "count": count,
                "ratio": count / len(mapped_df),
            }
        )
    for indicator in INDICATOR_COLUMNS:
        rows.append(
            {
                "category": "indicator_mean",
                "value": indicator,
                "count": len(mapped_df),
                "ratio": float(mapped_df[indicator].mean()),
            }
        )
    return pd.DataFrame(rows)
