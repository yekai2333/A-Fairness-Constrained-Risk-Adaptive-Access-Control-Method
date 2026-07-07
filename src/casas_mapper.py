"""Map CASAS events and reproducibly inject behavior-level anomalies.

CASAS has no native attack labels. Injection is selected independently of the
seven risk indicators, then raw event observations are perturbed. Indicators
are extracted from the perturbed stream without reading the injected label.
"""

from collections import Counter, deque
import hashlib
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.data_generator import INDICATOR_COLUMNS


EXTERIOR_TERMS = ("outsidedoor", "frontdoor", "backdoor", "enter_home", "leave_home", "step_out")
SENSITIVE_TERMS = EXTERIOR_TERMS + ("med", "cook", "stove", "bathe", "shower")
VALID_STATES = {"ON", "OFF", "OPEN", "CLOSE", "PRESENT", "ABSENT"}
RISK_LABEL_SCORES = {"low": 0.20, "medium": 0.60, "high": 0.90}


def _family(home_id):
    match = re.match(r"[A-Za-z]+", home_id)
    return match.group(0).upper() if match else "OTHER"


def _contains_any(value, terms):
    lowered = str(value).lower()
    return any(term in lowered for term in terms)


def _parse_activity(raw_value, active_activity):
    text = "" if pd.isna(raw_value) else str(raw_value).strip()
    if not text:
        return active_activity, active_activity
    match = re.match(r'(.+?)="(begin|end)"$', text)
    if not match:
        return text, text
    activity, marker = match.groups()
    if marker == "begin":
        return activity, activity
    event_activity = activity
    return event_activity, None


def _home_seed(random_seed, home_id):
    digest = hashlib.sha256(home_id.encode("utf-8")).digest()
    return int(random_seed) + int.from_bytes(digest[:4], "little")


def _injection_plan(size, rng, medium_rate, high_rate, warmup_events):
    labels = np.full(size, "low", dtype=object)
    reasons = np.full(size, "not_injected", dtype=object)
    eligible = np.arange(min(int(warmup_events), size), size)
    rng.shuffle(eligible)
    high_count = int(round(len(eligible) * float(high_rate)))
    medium_count = int(round(len(eligible) * float(medium_rate)))
    high_indexes = eligible[:high_count]
    medium_indexes = eligible[high_count : high_count + medium_count]
    labels[high_indexes] = "high"
    labels[medium_indexes] = "medium"
    high_types = rng.choice(
        ["invalid_operation_burst", "unknown_sensor_burst", "off_hours_unknown_sensor"],
        size=len(high_indexes),
    )
    medium_types = rng.choice(
        ["invalid_operation", "rapid_replay", "unusual_sensor_transition"],
        size=len(medium_indexes),
    )
    reasons[high_indexes] = high_types
    reasons[medium_indexes] = medium_types
    return labels, reasons


def map_casas_file(
    path,
    max_events=None,
    entropy_window=30,
    random_seed=42,
    medium_anomaly_rate=0.08,
    high_anomaly_rate=0.04,
    warmup_events=100,
):
    path = Path(path)
    home_id = path.stem.lower()
    raw = pd.read_csv(
        path,
        names=["date", "time", "sensor", "state", "activity_marker"],
        header=None,
        nrows=max_events,
        dtype=str,
        on_bad_lines="skip",
    )
    timestamps = pd.to_datetime(
        raw["date"].str.strip() + " " + raw["time"].str.strip(),
        errors="coerce",
    )
    valid = timestamps.notna() & raw["sensor"].notna() & raw["state"].notna()
    raw = raw.loc[valid].reset_index(drop=True)
    timestamps = timestamps.loc[valid].reset_index(drop=True)
    rng = np.random.default_rng(_home_seed(random_seed, home_id))
    injected_labels, injection_types = _injection_plan(
        len(raw),
        rng,
        medium_anomaly_rate,
        high_anomaly_rate,
        warmup_events,
    )

    rows = []
    active_activity = None
    previous_sensor = None
    previous_time = None
    recent_sensors = deque(maxlen=int(entropy_window))
    sensor_counts = Counter()
    transition_counts = Counter()
    historical_signal = 0.0

    for index, record in raw.iterrows():
        original_timestamp = timestamps.iloc[index]
        timestamp = original_timestamp
        sensor = str(record["sensor"]).strip()
        state = str(record["state"]).strip()
        injected_label = injected_labels[index]
        injection_type = injection_types[index]
        if injection_type in {"invalid_operation", "invalid_operation_burst"}:
            state = "UNAUTHORIZED_STATE"
        if injection_type in {
            "unknown_sensor_burst",
            "off_hours_unknown_sensor",
            "unusual_sensor_transition",
        }:
            sensor = f"InjectedUnknownZone{index % 7}"
        if injection_type in {"rapid_replay", "invalid_operation_burst", "unknown_sensor_burst"}:
            if previous_time is not None:
                timestamp = previous_time + pd.Timedelta(milliseconds=100)
        if injection_type == "off_hours_unknown_sensor":
            timestamp = timestamp.replace(hour=2, minute=index % 60)
        activity, active_activity = _parse_activity(
            record.get("activity_marker"),
            active_activity,
        )
        activity = activity or "Unlabeled"
        hour = timestamp.hour + timestamp.minute / 60.0
        night = hour < 6.0 or hour >= 23.0
        exterior = _contains_any(sensor, EXTERIOR_TERMS) or _contains_any(
            activity, EXTERIOR_TERMS
        )
        sensitive = exterior or _contains_any(sensor, SENSITIVE_TERMS) or _contains_any(
            activity, SENSITIVE_TERMS
        )

        elapsed = (
            300.0
            if previous_time is None
            else max((timestamp - previous_time).total_seconds(), 0.0)
        )
        rapid = float(np.exp(-elapsed / 30.0))
        transition = (previous_sensor, sensor)
        transition_seen = transition_counts[transition]
        source_destination_anomaly = 1.0 / (1.0 + transition_seen)
        known_state = state.upper() in VALID_STATES or bool(
            re.fullmatch(r"-?\d+(\.\d+)?", state)
        )

        if recent_sensors:
            counts = np.asarray(list(Counter(recent_sensors).values()), dtype=float)
            probabilities = counts / counts.sum()
            entropy = float(
                -(probabilities * np.log(probabilities + 1e-12)).sum()
                / np.log(max(len(counts), 2))
            )
        else:
            entropy = 0.0

        role_risk = 0.90 if exterior else (0.65 if sensitive else 0.25)
        historical_risk = float(np.clip(historical_signal, 0.0, 1.0))
        time_deviation = (
            min(abs(hour - 12.0) / 12.0, 1.0)
            if activity == "Unlabeled"
            else float(night)
        )

        rows.append(
            {
                "user_id": home_id,
                "session_id": f"{home_id}_{timestamp.date().isoformat()}",
                "request_id": f"casas_{home_id}_{index:08d}",
                "timestamp": timestamp.isoformat(),
                "event_order": index,
                "original_timestamp": original_timestamp.isoformat(),
                "user_type": activity,
                "fairness_group": _family(home_id),
                "sensor": sensor,
                "sensor_state": state,
                "activity": activity,
                "role_privilege_level": role_risk * 3.0,
                "risk_history_decay": historical_risk,
                "time_activity_deviation": time_deviation,
                "geo_mobility_anomaly": source_destination_anomaly,
                "api_call_compliance": 1.0 if known_state else 0.20,
                "abnormal_request_ratio": rapid,
                "network_fluctuation_entropy": entropy,
                "true_risk_score": RISK_LABEL_SCORES[injected_label],
                "true_risk_label": injected_label,
                "label_source": "injected_anomaly",
                "label_reason": injection_type,
            }
        )
        observed_signal = (
            0.45 * (1.0 - float(known_state))
            + 0.30 * rapid
            + 0.25 * source_destination_anomaly
        )
        historical_signal = 0.90 * historical_signal + 0.10 * observed_signal
        sensor_counts[sensor] += 1
        transition_counts[transition] += 1
        recent_sensors.append(sensor)
        previous_sensor = sensor
        previous_time = timestamp

    return pd.DataFrame(rows)


def map_casas_dataset(
    source_dir,
    files,
    max_events_per_file,
    entropy_window,
    random_seed=42,
    medium_anomaly_rate=0.08,
    high_anomaly_rate=0.04,
    warmup_events=100,
):
    frames = [
        map_casas_file(
            Path(source_dir) / filename,
            max_events=max_events_per_file,
            entropy_window=entropy_window,
            random_seed=random_seed,
            medium_anomaly_rate=medium_anomaly_rate,
            high_anomaly_rate=high_anomaly_rate,
            warmup_events=warmup_events,
        )
        for filename in files
    ]
    mapped = pd.concat(frames, ignore_index=True)
    return mapped


def chronological_three_way_split(mapped, train_ratio, validation_ratio):
    train_parts = []
    validation_parts = []
    test_parts = []
    for _, home in mapped.groupby("user_id", sort=True):
        home = home.sort_values("event_order")
        train_end = max(1, int(len(home) * train_ratio))
        validation_end = max(train_end + 1, int(len(home) * (train_ratio + validation_ratio)))
        validation_end = min(validation_end, len(home) - 1)
        train_parts.append(home.iloc[:train_end])
        validation_parts.append(home.iloc[train_end:validation_end])
        test_parts.append(home.iloc[validation_end:])
    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(validation_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )


def aggregate_casas_windows(mapped, window_seconds=60):
    """Aggregate event-level CASAS requests into fixed temporal windows."""
    frame = mapped.copy()
    original_time = pd.to_datetime(frame["original_timestamp"], errors="coerce")
    if original_time.isna().any():
        raise ValueError("CASAS window aggregation requires valid original_timestamp")
    frame["_window_start"] = original_time.dt.floor(f"{int(window_seconds)}s")
    label_rank = frame["true_risk_label"].map({"low": 0, "medium": 1, "high": 2})
    frame["_label_rank"] = label_rank

    rows = []
    for (user_id, window_start), window in frame.groupby(
        ["user_id", "_window_start"],
        sort=True,
    ):
        highest = int(window["_label_rank"].max())
        label = {0: "low", 1: "medium", 2: "high"}[highest]
        reasons = sorted(
            set(window.loc[window["true_risk_label"].ne("low"), "label_reason"])
        )
        rows.append(
            {
                "user_id": user_id,
                "session_id": f"{user_id}_{window_start.date().isoformat()}",
                "request_id": (
                    f"casas_window_{user_id}_"
                    f"{window_start.strftime('%Y%m%d%H%M%S')}"
                ),
                "timestamp": window["timestamp"].min(),
                "event_order": int(window["event_order"].min()),
                "original_timestamp": window_start.isoformat(),
                "user_type": "windowed_activity",
                "fairness_group": window["fairness_group"].iloc[0],
                "sensor": "|".join(sorted(set(window["sensor"].astype(str)))[:10]),
                "sensor_state": "window",
                "activity": "|".join(
                    sorted(set(window["activity"].astype(str)))[:10]
                ),
                "event_count": len(window),
                "role_privilege_level": window["role_privilege_level"].max(),
                "risk_history_decay": window["risk_history_decay"].max(),
                "time_activity_deviation": window[
                    "time_activity_deviation"
                ].max(),
                "geo_mobility_anomaly": window["geo_mobility_anomaly"].max(),
                "api_call_compliance": window["api_call_compliance"].min(),
                "abnormal_request_ratio": window[
                    "abnormal_request_ratio"
                ].max(),
                "network_fluctuation_entropy": window[
                    "network_fluctuation_entropy"
                ].mean(),
                "true_risk_score": RISK_LABEL_SCORES[label],
                "true_risk_label": label,
                "label_source": "injected_anomaly_window",
                "label_reason": "|".join(reasons) if reasons else "not_injected",
            }
        )
    return pd.DataFrame(rows)
