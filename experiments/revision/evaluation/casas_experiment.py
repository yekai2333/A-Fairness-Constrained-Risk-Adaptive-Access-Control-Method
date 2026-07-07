"""CASAS injected-anomaly fairness evaluation using the shared pipeline."""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.casas_mapper import map_casas_dataset, chronological_three_way_split
from src.config import load_config, project_path
from src.experiment_pipeline import (
    prediction_audit,
    run_fairness_experiment,
    serializable_joint_calibration,
    serializable_threshold_search,
)


def main():
    config = load_config()
    settings = config["casas_experiment"]
    fairness_settings = config["fairness"]
    injection = settings["anomaly_injection"]
    source_dir = project_path(settings["source_dir"])
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    mapped = map_casas_dataset(
        source_dir,
        settings["files"],
        settings["max_events_per_file"],
        settings["entropy_window"],
        random_seed=config["random_seed"],
        medium_anomaly_rate=injection["medium_rate"],
        high_anomaly_rate=injection["high_rate"],
        warmup_events=injection["warmup_events"],
    )
    train_raw, validation_raw, test_raw = chronological_three_way_split(
        mapped,
        settings["train_ratio"],
        settings["validation_ratio"],
    )
    result = run_fairness_experiment(
        train_raw,
        validation_raw,
        test_raw,
        config,
        metadata={
            "dataset": "CASAS",
            "label_source": "injected_anomaly",
        },
    )

    mapped.to_csv(processed_dir / settings["mapped_file"], index=False)
    result.train.to_csv(processed_dir / settings["train_file"], index=False)
    result.validation.to_csv(
        processed_dir / settings["validation_file"], index=False
    )
    result.test.to_csv(processed_dir / settings["test_file"], index=False)

    group_column = fairness_settings["group_column"]
    audit = prediction_audit(
        result,
        [
            "request_id",
            "user_id",
            group_column,
            "timestamp",
            "original_timestamp",
            "sensor",
            "activity",
            "true_risk_label",
            "label_source",
            "label_reason",
        ],
        group_column,
    )
    outputs = [
        (settings["metrics_file"], result.metrics),
        (settings["group_metrics_file"], result.group_metrics),
        (settings["predictions_file"], audit),
        (settings["threshold_search_file"], serializable_threshold_search(result)),
        (
            config["fairness"]["joint_validation_file"].replace(
                "fairness_", "casas_fairness_"
            ),
            serializable_joint_calibration(result),
        ),
    ]
    for filename, frame in outputs:
        path = results_dir / filename
        frame.to_csv(path, index=False)
        print(f"Saved: {path}")

    print(
        f"CASAS rows train/validation/test: "
        f"{len(result.train)}/{len(result.validation)}/{len(result.test)}"
    )
    print(f"CASAS homes: {', '.join(sorted(mapped['user_id'].unique()))}")
    print(
        "Labels are reproducible injected anomalies; original CASAS activities "
        "are retained only as event context."
    )
    print(f"Selected thresholds: {result.calibration.thresholds}")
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
            ]
        ].round(6).to_string(index=False)
    )


if __name__ == "__main__":
    main()
