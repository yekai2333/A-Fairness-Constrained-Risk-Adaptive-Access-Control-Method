from copy import deepcopy
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.metrics import evaluate_classification, timed_call
from src.models import classify_risk_scores, fit_topsis_model, predict_topsis_model
from src.plot_style import METRIC_COLORS, paper_subplots, save_figure, style_axis


def _plot_metrics(metrics_df, figures_dir, figure_name):
    fig, ax = paper_subplots(figsize=(9, 5.5))
    ax.plot(metrics_df["lambda"], metrics_df["accuracy"], marker="o", color=METRIC_COLORS["Accuracy"], label="Accuracy")
    ax.plot(metrics_df["lambda"], metrics_df["f1_macro"], marker="s", color=METRIC_COLORS["Macro F1"], label="Macro F1")
    ax.plot(
        metrics_df["lambda"],
        metrics_df["auc_high_risk_ovr"],
        marker="^",
        color=METRIC_COLORS["High-risk AUC"],
        label="High-risk AUC",
    )
    ax.set_xlabel(r"Time-decay coefficient $\lambda$")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    style_axis(ax)
    ax.legend()
    save_figure(fig, figures_dir, figure_name)


def main():
    config = load_config()
    preprocessing = config["preprocessing"]
    settings = config["lambda_sensitivity"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    figures_dir = project_path(config["project"]["figures_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(processed_dir / preprocessing["train_file"])
    test = pd.read_csv(processed_dir / preprocessing["test_file"])
    ours_settings = config["baseline_comparison"]["ours"]
    thresholds = {
        "medium": ours_settings["medium_threshold"],
        "high": ours_settings["high_threshold"],
    }
    metrics_rows = []

    for decay_lambda in settings["values"]:
        lambda_config = deepcopy(config)
        lambda_config["model"]["time_decay_lambda"] = float(decay_lambda)
        training_start = perf_counter()
        fitted_model = fit_topsis_model(
            train,
            fuzzy_mode="it2fs",
            use_critic=True,
            use_time_decay=True,
            weight_strategy=ours_settings["weight_strategy"],
            config=lambda_config,
        )
        training_time = perf_counter() - training_start
        result, inference_time = timed_call(
            predict_topsis_model,
            test,
            fitted_model,
            lambda_config,
        )
        risk_level = classify_risk_scores(
            result.risk_score,
            config=lambda_config,
            thresholds=thresholds,
        )
        metrics = evaluate_classification(
            test["true_risk_label"],
            risk_level,
            inference_time,
            high_risk_score=result.risk_score,
            model_name=f"lambda={decay_lambda}",
        )
        metrics["lambda"] = float(decay_lambda)
        metrics["average_risk_score"] = float(result.risk_score.mean())
        metrics["training_time_seconds"] = training_time
        metrics_rows.append(metrics)

    metrics_df = pd.DataFrame(metrics_rows).sort_values("lambda")
    metrics_path = results_dir / settings["metrics_file"]
    metrics_df.to_csv(metrics_path, index=False)
    _plot_metrics(metrics_df, figures_dir, settings["figure_name"])

    print(f"Saved lambda sensitivity metrics: {metrics_path}")
    print(f"Saved figures: {figures_dir / settings['figure_name']}.png and .pdf")
    print("\nLambda sensitivity:")
    print(
        metrics_df[
            [
                "lambda",
                "accuracy",
                "f1_macro",
                "auc_high_risk_ovr",
                "false_positive_rate_high",
                "false_negative_rate_high",
                "average_risk_score",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
