"""Run the three selected literature access-control baselines and merge results."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.revision.evaluation.risk_baseline_main_experiment import (
    _calibrated_prediction,
    _metrics,
    _select_thresholds,
    _splits,
)
from src.config import load_config, project_path
from src.experiment_pipeline import run_fairness_experiment
from src.metrics import timed_call
from src.recent_dynamic_baselines import (
    DRTBAC_NAME,
    IFTAC_NAME,
    SCRBAC_NAME,
    fit_recent_dynamic_baselines,
    predict_recent_dynamic_baseline,
)


SELECTED_METHODS = [DRTBAC_NAME, SCRBAC_NAME, IFTAC_NAME]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["CASAS", "UNSW-NB15", "LANL"],
    )
    args = parser.parse_args()

    config = load_config()
    settings = config["risk_baseline_main_experiment"]
    config["random_seed"] = 42
    config["supervised_calibration"]["type"] = settings["calibration_type"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    datasets = args.datasets or settings["datasets"]
    rows = []

    for dataset in datasets:
        train_raw, validation_raw, test_raw = _splits(
            dataset,
            config,
            processed_dir,
            settings,
        )
        proposed = run_fairness_experiment(
            train_raw,
            validation_raw,
            test_raw,
            config,
            metadata={"dataset": dataset},
        )
        start = perf_counter()
        fitted = fit_recent_dynamic_baselines(
            proposed.train,
            config,
            selected_methods=SELECTED_METHODS,
        )
        total_training_time = perf_counter() - start

        for model_name in SELECTED_METHODS:
            model = fitted[model_name]
            validation_prediction = predict_recent_dynamic_baseline(
                model,
                proposed.validation,
            )
            thresholds, _, threshold_feasible = _select_thresholds(
                validation_prediction,
                proposed.validation,
                settings,
                config,
            )
            raw_prediction, elapsed = timed_call(
                predict_recent_dynamic_baseline,
                model,
                proposed.test,
            )
            prediction = _calibrated_prediction(
                raw_prediction,
                thresholds,
                config,
            )
            row = _metrics(
                proposed.test,
                prediction,
                elapsed,
                model_name,
                total_training_time / len(SELECTED_METHODS),
            )
            row["dataset"] = dataset
            row["medium_threshold"] = thresholds["medium"]
            row["high_threshold"] = thresholds["high"]
            row["threshold_security_feasible"] = threshold_feasible
            rows.append(row)
        print(f"Completed literature access-control baselines: {dataset}")

    new_metrics = pd.DataFrame(rows)
    output_path = results_dir / settings["metrics_file"]
    if output_path.exists():
        existing = pd.read_csv(output_path)
        existing = existing[
            ~existing["model"].astype(str).isin(SELECTED_METHODS)
        ]
        existing = existing[
            ~(
                existing["dataset"].astype(str).isin(datasets)
                & existing["model"].astype(str).isin(SELECTED_METHODS)
            )
        ]
        merged = pd.concat([existing, new_metrics], ignore_index=True)
    else:
        merged = new_metrics
    merged.to_csv(output_path, index=False)
    new_path = results_dir / "literature_access_baseline_metrics.csv"
    new_metrics.to_csv(new_path, index=False)

    print(f"Saved merged metrics: {output_path}")
    print(f"Saved new-method metrics: {new_path}")
    print(
        new_metrics[
            [
                "dataset",
                "model",
                "accuracy",
                "f1_macro",
                "f1_weighted",
                "auc_high_risk_ovr",
                "false_positive_rate_high",
                "false_negative_rate_high",
                "training_time_seconds",
                "execution_time_seconds",
            ]
        ].round(6).to_string(index=False)
    )


if __name__ == "__main__":
    main()
