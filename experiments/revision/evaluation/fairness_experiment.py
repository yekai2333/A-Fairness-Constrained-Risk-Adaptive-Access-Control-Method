"""Controlled-data fairness evaluation using the shared pipeline."""

from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.experiment_pipeline import (
    prediction_audit,
    run_fairness_experiment,
    serializable_joint_calibration,
    serializable_threshold_search,
)
from src.preprocess import stratified_group_split


def main():
    config = load_config()
    settings = config["preprocessing"]
    fairness_settings = config["fairness"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    original_train = pd.read_csv(processed_dir / settings["train_file"])
    test = pd.read_csv(processed_dir / settings["test_file"])
    fit_ratio = 1.0 - float(fairness_settings["validation_ratio"])
    train, validation = stratified_group_split(
        original_train,
        train_ratio=fit_ratio,
        random_seed=config["random_seed"] + 1,
    )
    result = run_fairness_experiment(
        train,
        validation,
        test,
        config,
        already_preprocessed=True,
        metadata={"dataset": "controlled"},
    )
    group_column = fairness_settings["group_column"]
    audit = prediction_audit(
        result,
        ["request_id", "user_id", group_column, "true_risk_label"],
        group_column,
    )
    outputs = {
        fairness_settings["metrics_file"]: result.metrics,
        fairness_settings["group_metrics_file"]: result.group_metrics,
        fairness_settings["threshold_search_file"]: serializable_threshold_search(result),
        fairness_settings["predictions_file"]: audit,
        fairness_settings["tradeoff_file"]: result.tradeoff,
        fairness_settings["joint_validation_file"]: serializable_joint_calibration(result),
    }
    for filename, frame in outputs.items():
        path = results_dir / filename
        frame.to_csv(path, index=False)
        print(f"Saved: {path}")

    print(f"Selected group thresholds: {result.calibration.thresholds}")
    print(
        f"Validation security constraint feasible: "
        f"{result.calibration.feasible}"
    )
    print(
        result.metrics[
            [
                "model",
                "accuracy",
                "f1_macro",
                "auc_high_risk_ovr",
                "false_negative_rate_high",
                "delta_fpr",
                "delta_fnr",
                "equalized_odds_difference",
                "deny_rate_difference",
            ]
        ].round(6).to_string(index=False)
    )


if __name__ == "__main__":
    main()
