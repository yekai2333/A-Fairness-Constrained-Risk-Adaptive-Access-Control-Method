import numpy as np
import pandas as pd

from src.data_generator import INDICATOR_COLUMNS


ATTACK_RISK_LABELS = {
    "Normal": "low",
    "Analysis": "medium",
    "Fuzzers": "medium",
    "Reconnaissance": "medium",
    "Backdoor": "high",
    "DoS": "high",
    "Exploits": "high",
    "Generic": "high",
    "Shellcode": "high",
    "Worms": "high",
}
RISK_LABEL_SCORES = {
    "low": 0.20,
    "medium": 0.60,
    "high": 0.90,
}
SERVICE_SENSITIVITY = {
    "-": 0.20,
    "dns": 0.30,
    "dhcp": 0.30,
    "http": 0.50,
    "ssl": 0.60,
    "smtp": 0.65,
    "pop3": 0.65,
    "ftp-data": 0.70,
    "ftp": 0.75,
    "ssh": 0.85,
    "snmp": 0.85,
    "radius": 0.90,
    "irc": 0.90,
}
SERVICE_PROTOCOLS = {
    "-": {"tcp", "udp", "arp", "ospf", "icmp"},
    "dns": {"tcp", "udp"},
    "dhcp": {"udp"},
    "http": {"tcp"},
    "ssl": {"tcp"},
    "smtp": {"tcp"},
    "pop3": {"tcp"},
    "ftp-data": {"tcp"},
    "ftp": {"tcp"},
    "ssh": {"tcp"},
    "snmp": {"udp"},
    "radius": {"udp"},
    "irc": {"tcp"},
}


def _bounded(values, scale):
    values = pd.to_numeric(values, errors="coerce").fillna(0.0).clip(lower=0.0)
    return values / (values + scale)


def _safe_ratio(numerator, denominator):
    numerator = pd.to_numeric(numerator, errors="coerce").fillna(0.0)
    denominator = pd.to_numeric(denominator, errors="coerce").fillna(0.0)
    return (numerator / denominator.replace(0.0, np.nan)).fillna(0.0).clip(0.0, 1.0)


def _protocol_compliance(service, protocol):
    values = []
    for service_name, protocol_name in zip(service.astype(str), protocol.astype(str)):
        expected = SERVICE_PROTOCOLS.get(service_name, set())
        values.append(1.0 if protocol_name in expected else 0.20)
    return np.asarray(values)


def map_unsw_nb15(raw_df, split_name):
    required_columns = {
        "id",
        "dur",
        "proto",
        "service",
        "state",
        "spkts",
        "dpkts",
        "sbytes",
        "dbytes",
        "sloss",
        "dloss",
        "sinpkt",
        "dinpkt",
        "sjit",
        "djit",
        "ct_state_ttl",
        "ct_dst_ltm",
        "ct_src_dport_ltm",
        "ct_dst_src_ltm",
        "ct_src_ltm",
        "attack_cat",
        "label",
    }
    missing_columns = sorted(required_columns - set(raw_df.columns))
    if missing_columns:
        raise ValueError(f"Missing UNSW-NB15 columns: {missing_columns}")

    mapped = pd.DataFrame(index=raw_df.index)
    split_prefix = f"unsw_{split_name}"
    mapped["user_id"] = raw_df["id"].map(lambda value: f"{split_prefix}_flow_{int(value):06d}")
    mapped["session_id"] = raw_df["id"].map(
        lambda value: f"{split_prefix}_session_{int(value):06d}"
    )
    mapped["request_id"] = raw_df["id"].map(
        lambda value: f"{split_prefix}_request_{int(value):06d}"
    )
    # The curated split omits raw timestamps. A constant timestamp keeps decay
    # neutral instead of inventing a chronological ordering.
    mapped["timestamp"] = "2015-01-01T00:00:00"
    mapped["user_type"] = raw_df["attack_cat"].astype(str)
    # Protocol family is retained only for fairness auditing/post-processing.
    protocol = raw_df["proto"].astype(str).str.lower()
    mapped["fairness_group"] = np.select(
        [protocol.eq("tcp"), protocol.eq("udp")],
        ["tcp", "udp"],
        default="other_protocol",
    )

    mapped["role_privilege_level"] = (
        raw_df["service"].astype(str).map(SERVICE_SENSITIVITY).fillna(0.45)
    )
    historical_context = (
        _bounded(raw_df["ct_state_ttl"], 2.0)
        + _bounded(raw_df["ct_dst_src_ltm"], 10.0)
    ) / 2.0
    mapped["risk_history_decay"] = historical_context

    interval_imbalance = (
        np.log1p(pd.to_numeric(raw_df["sinpkt"], errors="coerce").fillna(0.0))
        - np.log1p(pd.to_numeric(raw_df["dinpkt"], errors="coerce").fillna(0.0))
    ).abs()
    mapped["time_activity_deviation"] = interval_imbalance / (interval_imbalance + 3.0)

    mapped["geo_mobility_anomaly"] = _safe_ratio(
        raw_df["ct_src_dport_ltm"],
        raw_df["ct_src_ltm"],
    )
    mapped["api_call_compliance"] = _protocol_compliance(
        raw_df["service"],
        raw_df["proto"],
    )

    source_port_context = _bounded(raw_df["ct_src_dport_ltm"], 10.0)
    destination_context = _bounded(raw_df["ct_dst_ltm"], 10.0)
    mapped["abnormal_request_ratio"] = (source_port_context + destination_context) / 2.0

    packet_loss_ratio = _safe_ratio(
        pd.to_numeric(raw_df["sloss"], errors="coerce").fillna(0.0)
        + pd.to_numeric(raw_df["dloss"], errors="coerce").fillna(0.0),
        pd.to_numeric(raw_df["spkts"], errors="coerce").fillna(0.0)
        + pd.to_numeric(raw_df["dpkts"], errors="coerce").fillna(0.0),
    )
    jitter = _bounded(
        pd.to_numeric(raw_df["sjit"], errors="coerce").fillna(0.0)
        + pd.to_numeric(raw_df["djit"], errors="coerce").fillna(0.0),
        100.0,
    )
    mapped["network_fluctuation_entropy"] = (packet_loss_ratio + jitter) / 2.0

    mapped["true_risk_label"] = raw_df["attack_cat"].map(ATTACK_RISK_LABELS)
    if mapped["true_risk_label"].isna().any():
        unknown = sorted(raw_df.loc[mapped["true_risk_label"].isna(), "attack_cat"].unique())
        raise ValueError(f"Unknown UNSW-NB15 attack categories: {unknown}")
    mapped["true_risk_score"] = mapped["true_risk_label"].map(RISK_LABEL_SCORES)
    mapped["attack_category"] = raw_df["attack_cat"].astype(str)
    mapped["binary_attack_label"] = pd.to_numeric(raw_df["label"], errors="raise").astype(int)

    output_columns = [
        "user_id",
        "session_id",
        "request_id",
        "timestamp",
        "user_type",
        "fairness_group",
        *INDICATOR_COLUMNS,
        "true_risk_score",
        "true_risk_label",
        "attack_category",
        "binary_attack_label",
    ]
    return mapped[output_columns]


def summarize_unsw_mapping(train_mapped, test_mapped):
    rows = []
    for split_name, mapped in [("train", train_mapped), ("test", test_mapped)]:
        rows.append(
            {"split": split_name, "category": "dataset", "value": "requests", "count": len(mapped), "ratio": 1.0}
        )
        for label, count in mapped["true_risk_label"].value_counts().sort_index().items():
            rows.append(
                {
                    "split": split_name,
                    "category": "true_risk_label",
                    "value": label,
                    "count": count,
                    "ratio": count / len(mapped),
                }
            )
        for category, count in mapped["attack_category"].value_counts().sort_index().items():
            rows.append(
                {
                    "split": split_name,
                    "category": "attack_category",
                    "value": category,
                    "count": count,
                    "ratio": count / len(mapped),
                }
            )
    return pd.DataFrame(rows)
