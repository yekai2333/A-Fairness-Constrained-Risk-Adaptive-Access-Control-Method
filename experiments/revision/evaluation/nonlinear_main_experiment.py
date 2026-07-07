"""Nonlinear calibration main experiment with CASAS window aggregation."""

from pathlib import Path
import sys

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.casas_mapper import (
    aggregate_casas_windows,
    chronological_three_way_split,
)
from src.config import load_config, project_path
from src.experiment_pipeline import format_thresholds, run_fairness_experiment
from src.lanl_auth_mapper import assign_lanl_fairness_group, chronological_split


def _stratified_split(frame, validation_ratio, seed):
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


def _splits(dataset, config, processed_dir, settings):
    validation_ratio = config["fairness"]["validation_ratio"]
    if dataset == "CASAS":
        casas = config["casas_experiment"]
        mapped = pd.read_csv(processed_dir / casas["mapped_file"])
        windowed = aggregate_casas_windows(
            mapped,
            window_seconds=settings["casas_window_seconds"],
        )
        return chronological_three_way_split(
            windowed,
            casas["train_ratio"],
            casas["validation_ratio"],
        )
    if dataset == "UNSW-NB15":
        unsw = config["unsw_nb15_experiment"]
        train_pool = pd.read_csv(processed_dir / unsw["mapped_train_file"])
        test = pd.read_csv(processed_dir / unsw["mapped_test_file"])
        train, validation = _stratified_split(
            train_pool,
            validation_ratio,
            config["random_seed"],
        )
        return train, validation, test
    if dataset == "LANL":
        lanl = config["lanl_auth_experiment"]
        mapped = pd.read_csv(processed_dir / lanl["mapped_file"])
        mapped = assign_lanl_fairness_group(mapped)
        train_pool, test = chronological_split(mapped, lanl["train_ratio"])
        train, validation = chronological_split(
            train_pool,
            1.0 - validation_ratio,
        )
        return train, validation, test
    raise ValueError(dataset)


def main():
    config = load_config()
    settings = config["nonlinear_main_experiment"]
    config["random_seed"] = 42
    config["supervised_calibration"]["type"] = settings["calibration_type"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics = []
    group_metrics = []
    selections = []

    for dataset in settings["datasets"]:
        train, validation, test = _splits(
            dataset, config, processed_dir, settings
        )
        result = run_fairness_experiment(
            train,
            validation,
            test,
            config,
            metadata={
                "dataset": dataset,
                "seed": 42,
                "calibration_type": settings["calibration_type"],
                "casas_window_seconds": (
                    settings["casas_window_seconds"]
                    if dataset == "CASAS"
                    else 0
                ),
            },
        )
        metrics.append(result.metrics)
        group_metrics.append(result.group_metrics)
        selections.append(
            {
                "dataset": dataset,
                "selected_beta": result.metrics["selected_beta"].iloc[0],
                "selected_fnr_limit": result.metrics[
                    "selected_fnr_limit"
                ].iloc[0],
                "validation_security_feasible": result.calibration.feasible,
                "thresholds": format_thresholds(
                    result.calibration.thresholds
                ),
                "train_rows": len(result.train),
                "validation_rows": len(result.validation),
                "test_rows": len(result.test),
            }
        )
        print(f"Completed nonlinear main experiment: {dataset}")

    outputs = {
        settings["metrics_file"]: pd.concat(metrics, ignore_index=True),
        settings["group_metrics_file"]: pd.concat(
            group_metrics, ignore_index=True
        ),
        settings["selection_file"]: pd.DataFrame(selections),
    }
    for filename, frame in outputs.items():
        path = results_dir / filename
        frame.to_csv(path, index=False)
        print(f"Saved: {path}")

    print(
        outputs[settings["metrics_file"]][
            [
                "dataset",
                "model",
                "accuracy",
                "f1_macro",
                "f1_weighted",
                "auc_high_risk_ovr",
                "false_negative_rate_high",
                "delta_fpr",
                "delta_fnr",
            ]
        ].round(6).to_string(index=False)
    )


if __name__ == "__main__":
    main()
