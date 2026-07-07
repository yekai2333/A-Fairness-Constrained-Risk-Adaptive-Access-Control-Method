"""Fixed-seed main experiment on CASAS, UNSW-NB15, and LANL.

This script reuses cached mapped data and never rescans the raw LANL log.
"""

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
from src.experiment_pipeline import (
    format_thresholds,
    run_fairness_experiment,
    serializable_joint_calibration,
)
from src.lanl_auth_mapper import assign_lanl_fairness_group, chronological_split
from experiments.revision.evaluation.risk_baseline_main_experiment import _splits


def _stratified_train_validation(frame, validation_ratio, seed):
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


def _dataset_splits(dataset, config, processed_dir):
    validation_ratio = config["fairness"]["validation_ratio"]
    if dataset == "CASAS":
        settings = config["casas_experiment"]
        mapped = pd.read_csv(processed_dir / settings["mapped_file"])
        return chronological_three_way_split(
            mapped,
            settings["train_ratio"],
            settings["validation_ratio"],
        )
    if dataset == "UNSW-NB15":
        settings = config["unsw_nb15_experiment"]
        train_pool = pd.read_csv(processed_dir / settings["mapped_train_file"])
        test = pd.read_csv(processed_dir / settings["mapped_test_file"])
        train, validation = _stratified_train_validation(
            train_pool,
            validation_ratio,
            config["random_seed"],
        )
        return train, validation, test
    if dataset == "LANL":
        settings = config["lanl_auth_experiment"]
        mapped = pd.read_csv(processed_dir / settings["mapped_file"])
        mapped = assign_lanl_fairness_group(mapped)
        train_pool, test = chronological_split(mapped, settings["train_ratio"])
        train, validation = chronological_split(
            train_pool,
            1.0 - validation_ratio,
        )
        return train, validation, test
    raise ValueError(f"Unsupported main-experiment dataset: {dataset}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["CASAS", "UNSW-NB15", "LANL"],
    )
    args = parser.parse_args()
    config = load_config()
    config["random_seed"] = 42
    settings = config["fairness_main_experiment"]
    risk_settings = config["risk_baseline_main_experiment"]
    config["supervised_calibration"]["type"] = risk_settings[
        "calibration_type"
    ]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics_frames = []
    group_frames = []
    calibration_frames = []
    selection_rows = []
    gamma_frames = []

    datasets = args.datasets or settings["datasets"]
    for dataset in datasets:
        train, validation, test = _splits(
            dataset,
            config,
            processed_dir,
            risk_settings,
        )
        result = run_fairness_experiment(
            train,
            validation,
            test,
            config,
            metadata={"dataset": dataset, "seed": 42},
        )
        metrics_frames.append(result.metrics)
        group_frames.append(result.group_metrics)
        calibration = serializable_joint_calibration(result)
        calibration.insert(0, "dataset", dataset)
        calibration_frames.append(calibration)
        selection_rows.append(
            {
                "dataset": dataset,
                "seed": 42,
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
        gamma_search = result.randomized_search.copy()
        if not gamma_search.empty:
            selected_gamma = float(
                result.metrics["randomized_mixing_strength"].iloc[0]
            )
            gamma_search.insert(0, "dataset", dataset)
            gamma_search["selected_beta"] = result.metrics[
                "selected_beta"
            ].iloc[0]
            gamma_search["selected_fnr_limit"] = result.metrics[
                "selected_fnr_limit"
            ].iloc[0]
            gamma_search["selected"] = np.isclose(
                gamma_search["gamma"],
                selected_gamma,
            )
            gamma_search["selected_constraint_mode"] = result.metrics[
                "fairness_constraint_mode"
            ].iloc[0]
            gamma_frames.append(gamma_search)
        print(
            f"Completed main experiment: {dataset}; "
            f"beta={selection_rows[-1]['selected_beta']}, "
            f"rho={selection_rows[-1]['selected_fnr_limit']}"
        )

    targeted_run = args.datasets is not None
    targeted_name = "_".join(
        dataset.lower().replace("-", "_") for dataset in datasets
    )
    metrics_file = (
        f"{targeted_name}_randomized_eo_main_metrics.csv"
        if targeted_run
        else settings["metrics_file"]
    )
    group_metrics_file = (
        f"{targeted_name}_randomized_eo_main_group_metrics.csv"
        if targeted_run
        else settings["group_metrics_file"]
    )
    joint_validation_file = (
        f"{targeted_name}_randomized_eo_joint_validation.csv"
        if targeted_run
        else settings["joint_validation_file"]
    )
    selection_file = (
        f"{targeted_name}_randomized_eo_selection.csv"
        if targeted_run
        else settings["selection_file"]
    )
    outputs = {
        metrics_file: pd.concat(metrics_frames, ignore_index=True),
        group_metrics_file: pd.concat(
            group_frames, ignore_index=True
        ),
        joint_validation_file: pd.concat(
            calibration_frames, ignore_index=True
        ),
        selection_file: pd.DataFrame(selection_rows),
        settings["gamma_validation_file"]: pd.concat(
            gamma_frames, ignore_index=True
        ),
    }
    for filename, frame in outputs.items():
        path = results_dir / filename
        frame.to_csv(path, index=False)
        print(f"Saved: {path}")

    print(
        outputs[metrics_file][
            [
                "dataset",
                "model",
                "accuracy",
                "f1_macro",
                "f1_weighted",
                "auc_high_risk_ovr",
                "false_positive_rate_high",
                "false_negative_rate_high",
                "delta_fpr",
                "delta_fnr",
                "equalized_odds_difference",
            ]
        ].round(6).to_string(index=False)
    )


if __name__ == "__main__":
    main()
