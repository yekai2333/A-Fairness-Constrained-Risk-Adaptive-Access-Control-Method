"""Create a reproducible event-aware LANL authentication sample.

The sampler preserves every red-team event and its security-relevant context,
while selecting background events with stable, stratified hash sampling. Input
order is preserved, so chronological experiment splits remain valid.
"""

from argparse import ArgumentParser
from bisect import bisect_left
from collections import defaultdict
import json
from pathlib import Path
import time
import zlib


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "LANL" / "auth.txt"
DEFAULT_REDTEAM = PROJECT_ROOT / "data" / "LANL" / "redteam.txt"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "LANL" / "auth_sample_2gb.txt"
DEFAULT_REPORT = PROJECT_ROOT / "results" / "lanl_event_aware_sampling.json"


def _read_redteam(path):
    rows = []
    with path.open("r", encoding="ascii", errors="replace") as source:
        for line in source:
            parts = line.rstrip("\r\n").split(",")
            if len(parts) != 4:
                continue
            event_time, user, source_computer, destination_computer = parts
            rows.append(
                (int(event_time), user, source_computer, destination_computer)
            )
    return rows


def _context(redteam_rows):
    exact = set()
    by_user = defaultdict(list)
    by_source = defaultdict(list)
    by_destination = defaultdict(list)
    red_users = set()
    red_sources = set()
    red_destinations = set()
    for event_time, user, source, destination in redteam_rows:
        exact.add((event_time, user, source, destination))
        by_user[user].append(event_time)
        by_source[source].append(event_time)
        by_destination[destination].append(event_time)
        red_users.add(user)
        red_sources.add(source)
        red_destinations.add(destination)
    for index in (by_user, by_source, by_destination):
        for values in index.values():
            values.sort()
    return {
        "exact": exact,
        "by_user": by_user,
        "by_source": by_source,
        "by_destination": by_destination,
        "red_users": red_users,
        "red_sources": red_sources,
        "red_destinations": red_destinations,
    }


def _near(index, key, event_time, window):
    values = index.get(key)
    if not values:
        return False
    position = bisect_left(values, event_time - window)
    return position < len(values) and values[position] <= event_time + window


def _stable_select(line, rate, seed):
    if rate >= 1.0:
        return True
    threshold = int(rate * (2**32 - 1))
    return zlib.crc32(line, seed) & 0xFFFFFFFF <= threshold


def _category(parts, context, high_window, medium_window):
    event_time = int(parts[0])
    source_user = parts[1]
    destination_user = parts[2]
    source_computer = parts[3]
    destination_computer = parts[4]
    authentication_type = parts[5]
    outcome = parts[8]

    exact = (
        (event_time, source_user, source_computer, destination_computer)
        in context["exact"]
        or (
            event_time,
            destination_user,
            source_computer,
            destination_computer,
        )
        in context["exact"]
    )
    source_high_context = _near(
        context["by_source"],
        source_computer,
        event_time,
        high_window,
    )
    user_high_context = (
        _near(
            context["by_user"],
            source_user,
            event_time,
            high_window,
        )
        or _near(
            context["by_user"],
            destination_user,
            event_time,
            high_window,
        )
    )
    high_context = (
        source_high_context
        or (
            user_high_context
            and destination_computer in context["red_destinations"]
        )
    )
    medium_context = (
        _near(
            context["by_user"],
            source_user,
            event_time,
            medium_window,
        )
        or _near(
            context["by_user"],
            destination_user,
            event_time,
            medium_window,
        )
        or _near(
            context["by_destination"],
            destination_computer,
            event_time,
            high_window,
        )
    )
    related_entity = (
        source_user in context["red_users"]
        or destination_user in context["red_users"]
    )
    if exact:
        return "exact_redteam", 1.0, True
    if high_context:
        return "high_context", 0.05, False
    if medium_context:
        return "medium_context", 0.03, False
    if outcome != "Success":
        return "failed_authentication", 0.08, False
    if related_entity:
        return "redteam_related_hard_negative", 0.08, False
    if authentication_type != "Kerberos":
        return "non_kerberos_background", 0.032, False
    return "kerberos_background", 0.020, False


def sample(args):
    source_path = args.source.resolve()
    redteam_path = args.redteam.resolve()
    output_path = args.output.resolve()
    report_path = args.report.resolve()
    if source_path == output_path:
        raise ValueError("Output must differ from the complete auth source")
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{output_path} already exists; pass --overwrite to replace it"
        )

    context = _context(_read_redteam(redteam_path))
    target_bytes = int(args.target_gib * 1024**3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    counters = defaultdict(int)
    input_bytes = 0
    output_bytes = 0
    valid_rows = 0
    invalid_rows = 0
    next_progress = 1024**3
    started = time.perf_counter()

    mode = "wb" if args.overwrite else "xb"
    with source_path.open("rb", buffering=8 * 1024 * 1024) as source:
        with output_path.open(mode, buffering=8 * 1024 * 1024) as output:
            for line in source:
                input_bytes += len(line)
                parts = line.rstrip(b"\r\n").split(b",")
                if len(parts) != 9:
                    invalid_rows += 1
                    continue
                try:
                    decoded = [part.decode("ascii") for part in parts]
                    category, rate, priority = _category(
                        decoded,
                        context,
                        args.high_window_seconds,
                        args.medium_window_seconds,
                    )
                except (UnicodeDecodeError, ValueError):
                    invalid_rows += 1
                    continue
                valid_rows += 1
                counters[f"seen_{category}"] += 1
                selected = priority or _stable_select(
                    line,
                    rate,
                    args.random_seed,
                )
                if selected:
                    # Non-priority rows respect the byte budget. Priority
                    # security context is always retained even near the limit.
                    if priority or output_bytes + len(line) <= target_bytes:
                        output.write(line)
                        output_bytes += len(line)
                        counters[f"selected_{category}"] += 1
                if input_bytes >= next_progress:
                    elapsed = time.perf_counter() - started
                    selected_counts = {
                        key[len("selected_"):]: value
                        for key, value in counters.items()
                        if key.startswith("selected_")
                    }
                    print(
                        f"scanned={input_bytes / 1024**3:.1f} GiB, "
                        f"selected={output_bytes / 1024**3:.3f} GiB, "
                        f"rows={valid_rows:,}, elapsed={elapsed / 60:.1f} min",
                        flush=True,
                    )
                    print(
                        "selected_by_category="
                        + json.dumps(selected_counts, sort_keys=True),
                        flush=True,
                    )
                    next_progress += 1024**3
                if (
                    args.max_scan_gib is not None
                    and input_bytes >= args.max_scan_gib * 1024**3
                ):
                    break

    elapsed = time.perf_counter() - started
    report = {
        "source": str(source_path),
        "redteam": str(redteam_path),
        "output": str(output_path),
        "source_bytes": source_path.stat().st_size,
        "target_bytes": target_bytes,
        "output_bytes": output_bytes,
        "output_gib": output_bytes / 1024**3,
        "valid_rows": valid_rows,
        "invalid_rows": invalid_rows,
        "high_window_seconds": args.high_window_seconds,
        "medium_window_seconds": args.medium_window_seconds,
        "random_seed": args.random_seed,
        "elapsed_seconds": elapsed,
        "counts": dict(sorted(counters.items())),
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--redteam", type=Path, default=DEFAULT_REDTEAM)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--target-gib", type=float, default=2.0)
    parser.add_argument("--high-window-seconds", type=int, default=3600)
    parser.add_argument("--medium-window-seconds", type=int, default=21600)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--max-scan-gib", type=float)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    sample(parse_args())
