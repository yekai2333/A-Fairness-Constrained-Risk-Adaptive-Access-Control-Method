"""Core risk-model ablation study.

Only indispensable architectural components are ablated here. The fairness
module is not duplicated: its with/without comparison is already reported by
the main experiment, while unconstrained EO is covered by fairness baselines.
"""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from experiments.revision.evaluation.risk_baseline_main_experiment import _splits
from src.baselines import (
    fit_ours_model,
    fit_ours_supervised_calibration,
    predict_ours_supervised_calibration,
    predict_rule_based_model,
)
from src.metrics import evaluate_classification, timed_call
from src.models import classify_risk_scores
from src.experiment_pipeline import (
    _apply_class_thresholds,
    _calibrate_class_thresholds,
)
from src.plot_style import COLORS, apply_paper_style, grouped_metric_bars, save_figure, style_axis
from src.preprocess import fit_preprocessor, transform_dataset


VARIANTS = {
    "Without fuzzy sets": {
        "calibrated": True,
        "fuzzy_mode": "none",
        "use_critic": True,
        "use_time_decay": True,
    },
    "Without CRITIC": {
        "calibrated": True,
        "fuzzy_mode": "it2fs",
        "use_critic": False,
        "use_time_decay": True,
    },
    "Without time decay": {
        "calibrated": True,
        "fuzzy_mode": "it2fs",
        "use_critic": True,
        "use_time_decay": False,
    },
    "Without nonlinear supervised calibration": {
        "calibrated": False,
        "fuzzy_mode": "it2fs",
        "use_critic": True,
        "use_time_decay": True,
    },
    "Full proposed risk model": {
        "calibrated": True,
        "fuzzy_mode": "it2fs",
        "use_critic": True,
        "use_time_decay": True,
    },
}


def _plot_metrics(metrics_df, figures_dir, figure_name):
    plot_metrics = ["accuracy", "f1_macro", "auc_high_risk_ovr"]
    labels = ["Accuracy", "Macro F1", "High-risk AUC"]
    fig, _ = grouped_metric_bars(
        metrics_df,
        "model",
        plot_metrics,
        labels,
        xlabel="Ablation variant",
        figsize=(11, 6),
    )
    save_figure(fig, figures_dir, figure_name)


def _plot_combined_metrics(metrics_df, figures_dir):
    """Combine all datasets into one paper-ready 3-by-3 ablation figure."""
    frame = metrics_df.copy()
    datasets = ["CASAS", "UNSW-NB15", "LANL"]
    metrics = [
        ("f1_macro", "Macro-F1"),
        ("auc_high_risk_ovr", "High-risk AUC"),
        ("false_negative_rate_high", "High-risk FNR"),
    ]
    short_labels = {
        "Without fuzzy sets": "w/o fuzzy sets",
        "Without CRITIC": "w/o CRITIC",
        "Without time decay": "w/o time decay",
        "Without nonlinear supervised calibration": "w/o nonlinear calibration",
        "Full proposed risk model": "Full model",
    }
    variants = list(VARIANTS)
    colors = [COLORS[index % len(COLORS)] for index in range(len(variants))]
    apply_paper_style()
    fig, axes = plt.subplots(
        len(datasets),
        len(metrics),
        figsize=(14.5, 10.5),
        sharex=True,
        sharey=True,
    )
    y = np.arange(len(variants))
    for row_index, dataset in enumerate(datasets):
        rows = (
            frame[frame["dataset"].eq(dataset)]
            .set_index("model")
            .reindex(variants)
        )
        for column_index, (metric, title) in enumerate(metrics):
            axis = axes[row_index, column_index]
            values = rows[metric].astype(float).to_numpy()
            bars = axis.barh(y, values, color=colors, height=0.68)
            axis.set_xlim(0.0, 1.05)
            axis.invert_yaxis()
            style_axis(axis, grid_axis="x")
            if row_index == 0:
                axis.set_title(title)
            if column_index == 0:
                axis.set_ylabel(dataset, fontweight="bold")
                axis.set_yticks(y)
                axis.set_yticklabels([short_labels[name] for name in variants])
            for bar, value in zip(bars, values):
                axis.text(
                    min(value + 0.012, 1.01),
                    bar.get_y() + bar.get_height() / 2,
                    f"{value:.3f}",
                    va="center",
                    fontsize=8,
                )
    fig.suptitle(
        "Ablation Study Across Three Datasets",
        fontsize=15,
        y=0.995,
    )
    save_figure(fig, figures_dir, "ablation_results_combined")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["CASAS", "UNSW-NB15", "LANL"],
    )
    args = parser.parse_args()
    config = load_config()
    settings = config["ablation_study"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    figures_dir = project_path(config["project"]["figures_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    risk_settings = config["risk_baseline_main_experiment"]
    config["random_seed"] = 42
    config["supervised_calibration"]["type"] = risk_settings[
        "calibration_type"
    ]
    datasets = args.datasets or risk_settings["datasets"]
    ours_settings = config["baseline_comparison"]["ours"]
    thresholds = {
        "medium": ours_settings["medium_threshold"],
        "high": ours_settings["high_threshold"],
    }
    metrics_rows = []
    prediction_frames = []

    for dataset in datasets:
        train_raw, validation_raw, test_raw = _splits(
            dataset,
            config,
            processed_dir,
            risk_settings,
        )
        artifacts = fit_preprocessor(train_raw, config)
        train = transform_dataset(train_raw, artifacts)
        validation = transform_dataset(validation_raw, artifacts)
        test = transform_dataset(test_raw, artifacts)
        prediction_frame = test[
            ["request_id", "user_id", "true_risk_label"]
        ].copy()
        prediction_frame.insert(0, "dataset", dataset)

        for model_name, variant in VARIANTS.items():
            specification = {
                key: value
                for key, value in variant.items()
                if key != "calibrated"
            }
            training_start = perf_counter()
            if variant["calibrated"]:
                fitted_model = fit_ours_supervised_calibration(
                    train,
                    config,
                    model_specification=specification,
                )
                training_time = perf_counter() - training_start
                validation_prediction = predict_ours_supervised_calibration(
                    fitted_model,
                    validation,
                    config,
                )
                class_thresholds = _calibrate_class_thresholds(
                    validation_prediction,
                    validation["true_risk_label"],
                    config.get("class_threshold_calibration", {}),
                )
                prediction, inference_time = timed_call(
                    predict_ours_supervised_calibration,
                    fitted_model,
                    test,
                    config,
                )
                if class_thresholds["applied"]:
                    prediction = _apply_class_thresholds(
                        prediction,
                        class_thresholds["high_threshold"],
                        class_thresholds["medium_threshold"],
                    )
            else:
                fitted_model = fit_ours_model(
                    train,
                    config,
                    model_specification=specification,
                )
                training_time = perf_counter() - training_start
                raw_prediction, inference_time = timed_call(
                    predict_rule_based_model,
                    fitted_model,
                    test,
                    config,
                )
                risk_level = classify_risk_scores(
                    raw_prediction.risk_score,
                    config=config,
                    thresholds=thresholds,
                )
                prediction = type(raw_prediction)(
                    raw_prediction.risk_score,
                    risk_level,
                    raw_prediction.access_decision,
                )
                class_thresholds = {
                    "applied": False,
                    "high_threshold": float("nan"),
                    "medium_threshold": float("nan"),
                }
            metrics = evaluate_classification(
                test["true_risk_label"],
                prediction.risk_level,
                inference_time,
                high_risk_score=prediction.risk_score,
                model_name=model_name,
            )
            metrics["dataset"] = dataset
            metrics["training_time_seconds"] = training_time
            metrics["class_threshold_calibration_applied"] = class_thresholds[
                "applied"
            ]
            metrics["selected_high_probability_threshold"] = class_thresholds[
                "high_threshold"
            ]
            metrics["selected_medium_probability_threshold"] = class_thresholds[
                "medium_threshold"
            ]
            metrics_rows.append(metrics)
            slug = model_name.lower().replace(" ", "_")
            prediction_frame[f"{slug}_risk_score"] = prediction.risk_score
            prediction_frame[f"{slug}_risk_level"] = prediction.risk_level
        prediction_frames.append(prediction_frame)

    metrics_df = pd.DataFrame(metrics_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    targeted_run = args.datasets is not None
    targeted_name = "_".join(
        dataset.lower().replace("-", "_") for dataset in datasets
    )
    metrics_file = (
        f"{targeted_name}_ablation_results.csv"
        if targeted_run
        else settings["metrics_file"]
    )
    predictions_file = (
        f"{targeted_name}_ablation_predictions.csv"
        if targeted_run
        else settings["predictions_file"]
    )
    metrics_path = results_dir / metrics_file
    predictions_path = results_dir / predictions_file
    metrics_df.to_csv(metrics_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    for dataset in datasets:
        dataset_metrics = metrics_df[metrics_df["dataset"].eq(dataset)]
        figure_name = (
            f"{settings['figure_name']}_"
            f"{dataset.lower().replace('-', '_')}"
        )
        _plot_metrics(dataset_metrics, figures_dir, figure_name)
    if set(datasets) == {"CASAS", "UNSW-NB15", "LANL"}:
        _plot_combined_metrics(metrics_df, figures_dir)

    print(f"Saved ablation metrics: {metrics_path}")
    print(f"Saved ablation predictions: {predictions_path}")
    print(f"Saved ablation figures for: {', '.join(datasets)}")
    print("\nAblation study:")
    print(
        metrics_df[
            [
                "dataset",
                "model",
                "accuracy",
                "f1_macro",
                "auc_high_risk_ovr",
                "false_positive_rate_high",
                "false_negative_rate_high",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
