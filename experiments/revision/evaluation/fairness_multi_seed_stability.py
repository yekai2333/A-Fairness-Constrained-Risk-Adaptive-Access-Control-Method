"""Multi-seed stability for joint beta/rho fairness calibration."""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.casas_mapper import chronological_three_way_split
from src.config import load_config, project_path
from src.experiment_pipeline import format_thresholds, run_fairness_experiment
from src.lanl_auth_mapper import assign_lanl_fairness_group, chronological_split
from src.preprocess import stratified_group_split


def _stratified_rows(frame, validation_ratio, seed):
    strata = (
        frame["fairness_group"].astype(str)
        + "|"
        + frame["true_risk_label"].astype(str)
    )
    return train_test_split(
        frame,
        test_size=validation_ratio,
        random_state=seed,
        stratify=strata,
    )


def _load_dataset(dataset, config, processed_dir):
    ratio = config["fairness"]["validation_ratio"]
    if dataset == "controlled":
        settings = config["preprocessing"]
        pool = pd.read_csv(processed_dir / settings["train_file"])
        test = pd.read_csv(processed_dir / settings["test_file"])

        def split(seed):
            return (*stratified_group_split(pool, 1.0 - ratio, seed), test, True)

        return split
    if dataset == "casas":
        settings = config["casas_experiment"]
        mapped = pd.read_csv(processed_dir / settings["mapped_file"])
        train_part, validation_part, test = chronological_three_way_split(
            mapped,
            settings["train_ratio"],
            settings["validation_ratio"],
        )
        train_pool = pd.concat([train_part, validation_part], ignore_index=True)

        def split(seed):
            train, validation = _stratified_rows(train_pool, ratio, seed)
            return train, validation, test, False

        return split
    if dataset == "unsw":
        settings = config["unsw_nb15_experiment"]
        pool = pd.read_csv(processed_dir / settings["mapped_train_file"])
        test = pd.read_csv(processed_dir / settings["mapped_test_file"])

        def split(seed):
            train, validation = _stratified_rows(pool, ratio, seed)
            return train, validation, test, False

        return split
    if dataset == "lanl":
        settings = config["lanl_auth_experiment"]
        mapped = pd.read_csv(processed_dir / settings["mapped_file"])
        mapped = assign_lanl_fairness_group(mapped)
        pool, test = chronological_split(mapped, settings["train_ratio"])

        def split(seed):
            train, validation = _stratified_rows(pool, ratio, seed)
            return train, validation, test, False

        return split
    raise ValueError(f"Unsupported fairness stability dataset: {dataset}")


def _summary(per_seed):
    metric_columns = [
        "accuracy",
        "f1_macro",
        "auc_high_risk_ovr",
        "false_positive_rate_high",
        "false_negative_rate_high",
        "delta_fpr",
        "delta_fnr",
        "equalized_odds_difference",
        "deny_rate_difference",
    ]
    rows = []
    for (dataset, model), group in per_seed.groupby(["dataset", "model"]):
        for metric in metric_columns:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            if values.empty:
                continue
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            half_width = 1.96 * std / np.sqrt(len(values))
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "metric": metric,
                    "seeds": len(values),
                    "mean": mean,
                    "std": std,
                    "ci95_lower": mean - half_width,
                    "ci95_upper": mean + half_width,
                }
            )
    return pd.DataFrame(rows)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    return parser.parse_args()


def main():
    args = _parse_args()
    config = load_config()
    settings = config["fairness_stability"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    datasets = args.datasets or settings["datasets"]
    seeds = args.seeds or settings["seeds"]
    for dataset in datasets:
        splitter = _load_dataset(dataset, config, processed_dir)
        for seed in seeds:
            run_config = dict(config)
            run_config["random_seed"] = int(seed)
            train, validation, test, preprocessed = splitter(int(seed))
            result = run_fairness_experiment(
                train,
                validation,
                test,
                run_config,
                already_preprocessed=preprocessed,
                metadata={"dataset": dataset, "seed": int(seed)},
            )
            for record in result.metrics.to_dict("records"):
                record["thresholds"] = format_thresholds(
                    result.calibration.thresholds
                )
                rows.append(record)
            print(
                f"Completed fairness stability: dataset={dataset}, seed={seed}, "
                f"beta={result.metrics['selected_beta'].iloc[0]}, "
                f"rho={result.metrics['selected_fnr_limit'].iloc[0]}"
            )

    per_seed = pd.DataFrame(rows)
    summary = _summary(per_seed)
    per_seed_path = results_dir / settings["per_seed_file"]
    summary_path = results_dir / settings["summary_file"]
    per_seed.to_csv(per_seed_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(f"Saved: {per_seed_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
