"""Map LANL authentication events to risk-aware access-control records.

The LANL auth log is a real enterprise authentication dataset, but it does not
contain a complete RBAC policy table. This mapper treats each authentication
event as an access request and uses the redteam file as attack ground truth.
Rows outside exact redteam events are labeled by transparent time-window rules.
"""

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import math
import random

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_generator import INDICATOR_COLUMNS


LANL_AUTH_COLUMNS = [
    "time",
    "source_user",
    "destination_user",
    "source_computer",
    "destination_computer",
    "authentication_type",
    "logon_type",
    "authentication_orientation",
    "outcome",
]
RISK_LABEL_SCORES = {"low": 0.20, "medium": 0.60, "high": 0.90}
BASE_TIMESTAMP = datetime(2015, 1, 1)


@dataclass
class UserState:
    risk_state: float = 0.0
    last_time: int = None
    last_source_computer: str = None
    total_events: int = 0
    failed_events: int = 0
    hour_counts: list = field(default_factory=lambda: [0] * 24)
    source_computers: set = field(default_factory=set)
    destination_computers: set = field(default_factory=set)


def _read_redteam(redteam_path):
    rows = []
    with redteam_path.open("r", encoding="utf-8", errors="replace") as source:
        for line in source:
            parts = line.strip().split(",")
            if len(parts) != 4:
                continue
            event_time, user, source_computer, destination_computer = parts
            rows.append(
                {
                    "time": int(event_time),
                    "user": user,
                    "source_computer": source_computer,
                    "destination_computer": destination_computer,
                }
            )
    return rows


def _build_redteam_context(redteam_rows):
    exact = set()
    by_user = defaultdict(list)
    by_source_computer = defaultdict(list)
    by_destination_computer = defaultdict(list)
    destination_computers = set()

    for row in redteam_rows:
        event_time = row["time"]
        user = row["user"]
        source_computer = row["source_computer"]
        destination_computer = row["destination_computer"]
        exact.add((str(event_time), user, source_computer, destination_computer))
        by_user[user].append(event_time)
        by_source_computer[source_computer].append(event_time)
        by_destination_computer[destination_computer].append(event_time)
        destination_computers.add(destination_computer)

    for time_index in (by_user, by_source_computer, by_destination_computer):
        for key in time_index:
            time_index[key].sort()
    return {
        "exact": exact,
        "by_user": by_user,
        "by_source_computer": by_source_computer,
        "by_destination_computer": by_destination_computer,
        "destination_computers": destination_computers,
    }


def _near_event(times, event_time, window_seconds):
    if not times:
        return False
    position = bisect_left(times, event_time - window_seconds)
    return position < len(times) and times[position] <= event_time + window_seconds


def _redteam_flags(parts, context, high_window_seconds, medium_window_seconds):
    (
        event_time,
        source_user,
        destination_user,
        source_computer,
        destination_computer,
        *_,
    ) = parts
    time_value = int(event_time)
    exact_source = (event_time, source_user, source_computer, destination_computer)
    exact_destination = (event_time, destination_user, source_computer, destination_computer)
    exact_match = exact_source in context["exact"] or exact_destination in context["exact"]
    source_computer_window = _near_event(
        context["by_source_computer"].get(source_computer, []),
        time_value,
        high_window_seconds,
    )
    user_high_window = _near_event(
        context["by_user"].get(source_user, []),
        time_value,
        high_window_seconds,
    )
    user_medium_window = _near_event(
        context["by_user"].get(source_user, []),
        time_value,
        medium_window_seconds,
    )
    destination_medium_window = _near_event(
        context["by_destination_computer"].get(destination_computer, []),
        time_value,
        high_window_seconds,
    )
    red_destination = destination_computer in context["destination_computers"]
    return {
        "exact_redteam_match": exact_match,
        "red_source_computer_window": source_computer_window,
        "red_user_high_window": user_high_window,
        "red_user_medium_window": user_medium_window,
        "red_destination_window": destination_medium_window,
        "red_destination": red_destination,
    }


def _risk_label(flags, outcome):
    if (
        flags["exact_redteam_match"]
        or flags["red_source_computer_window"]
        or (flags["red_user_high_window"] and flags["red_destination"])
    ):
        return "high", "redteam_attack_context"
    if flags["red_user_medium_window"] or flags["red_destination_window"] or outcome != "Success":
        return "medium", "redteam_neighbor_or_failed_auth"
    return "low", "normal_authentication"


def _account_privilege(destination_user):
    account = destination_user.upper()
    if account.startswith("SYSTEM@") or "ADMIN" in account:
        return 3.0
    if account.startswith("U"):
        return 2.0
    if "$@" in account:
        return 1.0
    return 1.5


def _api_compliance(authentication_type, logon_type, orientation, outcome):
    if outcome != "Success":
        return 0.10
    score = 1.0
    if authentication_type not in {"Kerberos", "Negotiate", "NTLM"}:
        score -= 0.35
    if logon_type not in {"Network", "Interactive", "Batch", "Service", "Unlock"}:
        score -= 0.25
    if orientation != "LogOn":
        score -= 0.20
    return float(np.clip(score, 0.0, 1.0))


def _safe_entropy_score(unique_count):
    return float(np.clip(math.log1p(unique_count) / math.log1p(20), 0.0, 1.0))


def _indicators(parts, label, flags, state, history_decay_seconds):
    (
        event_time,
        source_user,
        destination_user,
        source_computer,
        destination_computer,
        authentication_type,
        logon_type,
        orientation,
        outcome,
    ) = parts
    time_value = int(event_time)
    elapsed = 0 if state.last_time is None else max(time_value - state.last_time, 0)
    decayed_history = state.risk_state * math.exp(-elapsed / max(history_decay_seconds, 1))
    failure = outcome != "Success"

    hour = (time_value // 3600) % 24
    if state.total_events < 5:
        time_deviation = 0.35
    else:
        common_hour_count = max(state.hour_counts)
        time_deviation = 1.0 - state.hour_counts[hour] / max(common_hour_count, 1)
        time_deviation = float(np.clip(time_deviation, 0.0, 1.0))

    source_changed = (
        state.last_source_computer is not None
        and source_computer != state.last_source_computer
    )
    source_is_new = source_computer not in state.source_computers
    source_anomaly = float(
        np.clip(0.60 * float(source_changed) + 0.40 * float(source_is_new), 0.0, 1.0)
    )

    target_is_new = destination_computer not in state.destination_computers
    rare_logon = logon_type not in {"Network", "Interactive", "Batch", "Service", "Unlock"}
    abnormal_request = (
        0.35 * float(failure)
        + 0.25 * float(target_is_new)
        + 0.20 * float(rare_logon)
        + 0.20 * float(label in {"medium", "high"})
    )

    return {
        "role_privilege_level": _account_privilege(destination_user),
        "risk_history_decay": float(np.clip(decayed_history, 0.0, 1.0)),
        "time_activity_deviation": time_deviation,
        "geo_mobility_anomaly": source_anomaly,
        "api_call_compliance": _api_compliance(
            authentication_type,
            logon_type,
            orientation,
            outcome,
        ),
        "abnormal_request_ratio": float(np.clip(abnormal_request, 0.0, 1.0)),
        "network_fluctuation_entropy": _safe_entropy_score(
            len(state.destination_computers)
        ),
    }


def _update_state(state, parts, label, history_decay_seconds):
    event_time, source_user, destination_user, source_computer, destination_computer, *rest = parts
    time_value = int(event_time)
    outcome = rest[-1]
    elapsed = 0 if state.last_time is None else max(time_value - state.last_time, 0)
    state.risk_state *= math.exp(-elapsed / max(history_decay_seconds, 1))
    if outcome != "Success":
        state.risk_state += 0.25
        state.failed_events += 1
    if label == "medium":
        state.risk_state += 0.30
    elif label == "high":
        state.risk_state += 0.80
    state.risk_state = float(np.clip(state.risk_state, 0.0, 1.0))
    state.last_time = time_value
    state.last_source_computer = source_computer
    state.total_events += 1
    state.hour_counts[(time_value // 3600) % 24] += 1
    if len(state.source_computers) < 128:
        state.source_computers.add(source_computer)
    if len(state.destination_computers) < 256:
        state.destination_computers.add(destination_computer)


def _reservoir_add(rows, row, max_size, seen_count, rng):
    if len(rows) < max_size:
        rows.append(row)
        return
    replacement_index = rng.randrange(seen_count)
    if replacement_index < max_size:
        rows[replacement_index] = row


def map_lanl_auth_sample(auth_path, redteam_path, settings):
    redteam_rows = _read_redteam(redteam_path)
    context = _build_redteam_context(redteam_rows)
    rng = random.Random(settings["random_seed"])
    selected = {"low": pd.DataFrame(), "medium": pd.DataFrame(), "high": pd.DataFrame()}
    seen_by_label = Counter()
    reason_counts = Counter()
    flag_counts = Counter()
    total_rows = 0

    chunks = pd.read_csv(
        auth_path,
        names=LANL_AUTH_COLUMNS,
        dtype=str,
        chunksize=settings.get("chunk_rows", 500_000),
        na_filter=False,
    )
    for chunk_index, chunk in enumerate(chunks, start=1):
        chunk = chunk.reset_index(drop=True)
        valid = chunk.ne("").all(axis=1) & chunk.ne("?").all(axis=1)
        chunk = chunk.loc[valid].reset_index(drop=True)
        if chunk.empty:
            continue
        mapped_chunk = _map_lanl_chunk(
            chunk,
            context,
            settings,
            chunk_index,
            total_rows,
        )
        total_rows += len(chunk)
        label_counts = mapped_chunk["true_risk_label"].value_counts()
        reason_counts.update(mapped_chunk["user_type"].value_counts().to_dict())
        for label, count in label_counts.items():
            seen_by_label[label] += int(count)
        for flag_name in [
            "exact_redteam_match",
            "red_source_computer_window",
            "red_user_high_window",
            "red_user_medium_window",
            "red_destination_window",
            "red_destination",
        ]:
            flag_counts[flag_name] += int(mapped_chunk[flag_name].sum())

        for label in ["low", "medium", "high"]:
            label_rows = mapped_chunk[mapped_chunk["true_risk_label"].eq(label)]
            if label_rows.empty:
                continue
            max_size = settings[f"max_{label}_samples"]
            combined = pd.concat([selected[label], label_rows], ignore_index=True)
            if len(combined) > max_size:
                combined = combined.sample(
                    n=max_size,
                    random_state=rng.randrange(0, 2**32 - 1),
                ).reset_index(drop=True)
            selected[label] = combined
        print(
            f"[LANL chunk {chunk_index}] scanned={total_rows:,}, "
            f"selected low/medium/high="
            f"{len(selected['low']):,}/{len(selected['medium']):,}/{len(selected['high']):,}"
        )

    mapped = pd.concat(
        [selected["low"], selected["medium"], selected["high"]],
        ignore_index=True,
    )
    mapped = mapped.sort_values(["event_time", "request_id"]).reset_index(drop=True)
    statistics = summarize_lanl_mapping(
        mapped,
        total_rows,
        seen_by_label,
        reason_counts,
        flag_counts,
        len(redteam_rows),
    )
    return mapped, statistics


def _near_flags_by_group(chunk, column, time_index, window_seconds):
    flags = np.zeros(len(chunk), dtype=bool)
    candidate_keys = set(time_index)
    candidates = chunk[column].isin(candidate_keys)
    if not candidates.any():
        return flags
    for key, indexes in chunk.loc[candidates].groupby(column).groups.items():
        red_times = np.asarray(time_index[key], dtype=np.int64)
        event_times = chunk.loc[indexes, "time_int"].to_numpy(dtype=np.int64)
        positions = np.searchsorted(red_times, event_times - window_seconds, side="left")
        within = (positions < len(red_times)) & (
            red_times[np.minimum(positions, len(red_times) - 1)] <= event_times + window_seconds
        )
        flags[np.asarray(indexes, dtype=int)] = within
    return flags


def _map_lanl_chunk(chunk, context, settings, chunk_index, offset):
    chunk = chunk.copy()
    chunk["time_int"] = pd.to_numeric(chunk["time"], errors="coerce").astype("int64")
    source_key = (
        chunk["time"]
        + "|"
        + chunk["source_user"]
        + "|"
        + chunk["source_computer"]
        + "|"
        + chunk["destination_computer"]
    )
    destination_key = (
        chunk["time"]
        + "|"
        + chunk["destination_user"]
        + "|"
        + chunk["source_computer"]
        + "|"
        + chunk["destination_computer"]
    )
    exact_keys = {
        f"{time}|{user}|{source}|{destination}"
        for time, user, source, destination in context["exact"]
    }
    exact_match = source_key.isin(exact_keys).to_numpy() | destination_key.isin(exact_keys).to_numpy()
    red_source_window = _near_flags_by_group(
        chunk,
        "source_computer",
        context["by_source_computer"],
        settings["high_window_seconds"],
    )
    red_user_high_window = _near_flags_by_group(
        chunk,
        "source_user",
        context["by_user"],
        settings["high_window_seconds"],
    )
    red_user_medium_window = _near_flags_by_group(
        chunk,
        "source_user",
        context["by_user"],
        settings["medium_window_seconds"],
    )
    red_destination_window = _near_flags_by_group(
        chunk,
        "destination_computer",
        context["by_destination_computer"],
        settings["high_window_seconds"],
    )
    red_destination = chunk["destination_computer"].isin(context["destination_computers"]).to_numpy()
    failed = chunk["outcome"].ne("Success").to_numpy()
    rare_logon = ~chunk["logon_type"].isin(["Network", "Interactive", "Batch", "Service", "Unlock"]).to_numpy()

    high = exact_match | red_source_window | (red_user_high_window & red_destination)
    medium = (~high) & (red_user_medium_window | red_destination_window | failed)
    labels = np.where(high, "high", np.where(medium, "medium", "low"))
    reasons = np.where(
        high,
        "redteam_attack_context",
        np.where(medium, "redteam_neighbor_or_failed_auth", "normal_authentication"),
    )

    destination_upper = chunk["destination_user"].str.upper()
    role_privilege = np.select(
        [
            destination_upper.str.startswith("SYSTEM@").to_numpy()
            | destination_upper.str.contains("ADMIN", regex=False).to_numpy(),
            destination_upper.str.startswith("U").to_numpy(),
            destination_upper.str.contains("$@", regex=False).to_numpy(),
        ],
        [3.0, 2.0, 1.0],
        default=1.5,
    )
    auth_ok = chunk["authentication_type"].isin(["Kerberos", "Negotiate", "NTLM"]).to_numpy()
    logon_ok = chunk["logon_type"].isin(["Network", "Interactive", "Batch", "Service", "Unlock"]).to_numpy()
    orientation_ok = chunk["authentication_orientation"].eq("LogOn").to_numpy()
    api_compliance = (
        1.0
        - 0.35 * (~auth_ok)
        - 0.25 * (~logon_ok)
        - 0.20 * (~orientation_ok)
        - 0.90 * failed
    ).clip(0.0, 1.0)

    hours = ((chunk["time_int"] // 3600) % 24).astype(int)
    hour_counts = hours.value_counts()
    time_deviation = 1.0 - hours.map(hour_counts).to_numpy() / max(hour_counts.max(), 1)
    destination_counts = chunk["destination_computer"].value_counts()
    destination_frequency = chunk["destination_computer"].map(destination_counts).to_numpy()
    source_computer_counts = chunk["source_computer"].value_counts()
    source_computer_frequency = chunk["source_computer"].map(source_computer_counts).to_numpy()
    historical_failure = (
        pd.Series(failed.astype(float), index=chunk.index)
        .groupby(chunk["source_user"])
        .transform(lambda values: values.shift().ewm(alpha=0.10, adjust=False).mean())
        .fillna(0.0)
        .to_numpy()
    )
    host_rarity = 1.0 - np.log1p(source_computer_frequency) / np.log1p(
        max(source_computer_counts.max(), 1)
    )
    destination_rarity = 1.0 - np.log1p(destination_frequency) / np.log1p(
        max(destination_counts.max(), 1)
    )
    network_entropy = 1.0 - np.log1p(destination_frequency) / np.log1p(destination_counts.max())

    mapped = pd.DataFrame(
        {
            "user_id": chunk["source_user"],
            "session_id": "lanl_" + chunk["source_user"] + "_" + chunk["source_computer"],
            "request_id": [
                f"lanl_{chunk_index}_{offset + index}_{time}_{source}_{destination}".replace("@", "_")
                for index, (time, source, destination) in enumerate(
                    zip(chunk["time"], chunk["source_computer"], chunk["destination_computer"])
                )
            ],
            "timestamp": [
                (BASE_TIMESTAMP + timedelta(seconds=int(value))).isoformat()
                for value in chunk["time_int"]
            ],
            "event_time": chunk["time_int"],
            "user_type": reasons,
            "fairness_group": np.where(
                chunk["authentication_type"].eq("Kerberos"),
                "kerberos_authentication",
                "non_kerberos_authentication",
            ),
            "role_privilege_level": role_privilege,
            # Feature extraction must not use red-team flags or derived labels.
            "risk_history_decay": historical_failure.clip(0.0, 1.0),
            "time_activity_deviation": time_deviation.clip(0.0, 1.0),
            "geo_mobility_anomaly": (
                0.45 * host_rarity
                + 0.35 * destination_rarity
                + 0.20
                * chunk["source_computer"].ne(
                    chunk["destination_computer"]
                ).to_numpy()
            ).clip(0.0, 1.0),
            "api_call_compliance": api_compliance,
            "abnormal_request_ratio": (
                0.50 * failed
                + 0.30 * rare_logon
                + 0.20 * destination_rarity
            ).clip(0.0, 1.0),
            "network_fluctuation_entropy": network_entropy.clip(0.0, 1.0),
            "true_risk_score": pd.Series(labels).map(RISK_LABEL_SCORES).to_numpy(),
            "true_risk_label": labels,
            "source_user": chunk["source_user"],
            "destination_user": chunk["destination_user"],
            "source_computer": chunk["source_computer"],
            "destination_computer": chunk["destination_computer"],
            "authentication_type": chunk["authentication_type"],
            "logon_type": chunk["logon_type"],
            "authentication_orientation": chunk["authentication_orientation"],
            "outcome": chunk["outcome"],
            "exact_redteam_match": exact_match,
            "red_source_computer_window": red_source_window,
            "red_user_high_window": red_user_high_window,
            "red_user_medium_window": red_user_medium_window,
            "red_destination_window": red_destination_window,
            "red_destination": red_destination,
        }
    )
    return mapped


def summarize_lanl_mapping(
    mapped,
    scanned_rows,
    seen_by_label,
    reason_counts,
    flag_counts,
    redteam_events,
):
    rows = [
        {
            "category": "source",
            "value": "scanned_auth_rows",
            "count": scanned_rows,
            "ratio": 1.0,
        },
        {
            "category": "source",
            "value": "redteam_events",
            "count": redteam_events,
            "ratio": redteam_events / max(scanned_rows, 1),
        },
        {
            "category": "mapped",
            "value": "sampled_requests",
            "count": len(mapped),
            "ratio": len(mapped) / max(scanned_rows, 1),
        },
    ]
    for label in ["low", "medium", "high"]:
        rows.append(
            {
                "category": "candidate_true_risk_label",
                "value": label,
                "count": int(seen_by_label[label]),
                "ratio": seen_by_label[label] / max(scanned_rows, 1),
            }
        )
        selected_count = int(mapped["true_risk_label"].eq(label).sum())
        rows.append(
            {
                "category": "selected_true_risk_label",
                "value": label,
                "count": selected_count,
                "ratio": selected_count / max(len(mapped), 1),
            }
        )
    for reason, count in reason_counts.items():
        rows.append(
            {
                "category": "label_reason",
                "value": reason,
                "count": int(count),
                "ratio": count / max(scanned_rows, 1),
            }
        )
    for flag_name, count in flag_counts.items():
        rows.append(
            {
                "category": "redteam_flag",
                "value": flag_name,
                "count": int(count),
                "ratio": count / max(scanned_rows, 1),
            }
        )
    return pd.DataFrame(rows)


def chronological_split(mapped, train_ratio):
    split_time = mapped["event_time"].quantile(train_ratio)
    train = mapped[mapped["event_time"] <= split_time].copy()
    test = mapped[mapped["event_time"] > split_time].copy()
    return train, test


def assign_lanl_fairness_group(mapped):
    """Assign supported, interpretable authentication-mechanism groups."""
    result = mapped.copy()
    result["fairness_group"] = np.where(
        result["authentication_type"].astype(str).eq("Kerberos"),
        "kerberos_authentication",
        "non_kerberos_authentication",
    )
    return result


def grouped_day_three_way_split(
    mapped,
    train_pool_ratio,
    validation_ratio,
    random_seed,
    min_group_class_samples=20,
):
    """Split LANL by disjoint days while preserving attack-day support."""
    frame = assign_lanl_fairness_group(mapped)
    frame = frame.copy()
    frame["_event_day"] = (
        pd.to_numeric(frame["event_time"], errors="raise").astype("int64")
        // 86400
    )
    days = (
        frame.groupby("_event_day")["true_risk_label"]
        .apply(lambda labels: labels.eq("high").any())
        .rename("has_high")
        .reset_index()
    )
    for attempt in range(100):
        seed = int(random_seed) + attempt
        train_pool_days, test_days = train_test_split(
            days,
            train_size=float(train_pool_ratio),
            random_state=seed,
            stratify=days["has_high"],
        )
        train_days, validation_days = train_test_split(
            train_pool_days,
            test_size=float(validation_ratio),
            random_state=seed,
            stratify=train_pool_days["has_high"],
        )
        splits = [
            frame[frame["_event_day"].isin(part["_event_day"])]
            .drop(columns="_event_day")
            .sort_values(["event_time", "request_id"])
            .reset_index(drop=True)
            for part in [train_days, validation_days, test_days]
        ]
        supported = True
        for split in splits:
            support = pd.crosstab(
                split["fairness_group"],
                split["true_risk_label"].eq("high"),
            )
            if not {False, True}.issubset(support.columns):
                supported = False
                break
            if (support[[False, True]] < int(min_group_class_samples)).any().any():
                supported = False
                break
        if supported:
            return tuple(splits)
    raise ValueError(
        "Unable to create day-disjoint LANL splits with sufficient "
        "group/class support after 100 deterministic attempts"
    )
