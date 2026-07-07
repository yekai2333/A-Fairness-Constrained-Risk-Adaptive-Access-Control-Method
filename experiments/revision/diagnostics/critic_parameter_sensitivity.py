from copy import deepcopy
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.metrics import evaluate_classification, timed_call
from src.models import classify_risk_scores, fit_topsis_model, predict_topsis_model
from src.plot_style import paper_subplots, save_figure


def _plot_heatmaps(metrics_df, figures_dir, figure_name):
    panels = [
        ("accuracy", "Accuracy"),
        ("f1_macro", "Macro F1"),
        ("auc_high_risk_ovr", "High-risk AUC"),
        ("false_positive_rate_high", "High-risk FPR"),
        ("false_negative_rate_high", "High-risk FNR"),
        ("role_privilege_weight", "Role privilege weight"),
    ]
    max_weights = sorted(metrics_df["constrained_max_weight"].unique())
    critic_ratios = sorted(metrics_df["blended_critic_ratio"].unique())

    fig, axes = paper_subplots(2, 3, figsize=(13, 8))
    for ax, (metric, title) in zip(axes.flat, panels):
        matrix = (
            metrics_df.pivot(
                index="constrained_max_weight",
                columns="blended_critic_ratio",
                values=metric,
            )
            .reindex(index=max_weights, columns=critic_ratios)
            .to_numpy()
        )
        image = ax.imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)
        ax.set_title(title)
        ax.set_xticks(np.arange(len(critic_ratios)))
        ax.set_xticklabels([f"{value:.2f}" for value in critic_ratios])
        ax.set_yticks(np.arange(len(max_weights)))
        ax.set_yticklabels([f"{value:.2f}" for value in max_weights])
        ax.set_xlabel("CRITIC blending ratio")
        ax.set_ylabel("Maximum CRITIC weight")
        for row_index in range(len(max_weights)):
            for column_index in range(len(critic_ratios)):
                value = matrix[row_index, column_index]
                ax.text(
                    column_index,
                    row_index,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color="white" if value >= 0.55 else "black",
                    fontsize=9,
                )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    save_figure(fig, figures_dir, figure_name)


def main():
    config = load_config()
    preprocessing = config["preprocessing"]
    settings = config["critic_parameter_sensitivity"]
    ours_settings = config["baseline_comparison"]["ours"]
    thresholds = {
        "medium": ours_settings["medium_threshold"],
        "high": ours_settings["high_threshold"],
    }
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    figures_dir = project_path(config["project"]["figures_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(processed_dir / preprocessing["train_file"])
    test = pd.read_csv(processed_dir / preprocessing["test_file"])
    metrics_rows = []
    weight_rows = []

    for max_weight in settings["constrained_max_weights"]:
        for critic_ratio in settings["blended_critic_ratios"]:
            run_config = deepcopy(config)
            run_config["critic_diagnostics"]["constrained_max_weight"] = float(max_weight)
            run_config["critic_diagnostics"]["blended_critic_ratio"] = float(critic_ratio)

            training_start = perf_counter()
            fitted_model = fit_topsis_model(
                train,
                fuzzy_mode="it2fs",
                use_critic=True,
                use_time_decay=True,
                weight_strategy="constrained_blended",
                config=run_config,
            )
            training_time = perf_counter() - training_start
            result, inference_time = timed_call(
                predict_topsis_model,
                test,
                fitted_model,
                run_config,
            )
            risk_level = classify_risk_scores(
                result.risk_score,
                config=run_config,
                thresholds=thresholds,
            )
            metrics = evaluate_classification(
                test["true_risk_label"],
                risk_level,
                inference_time,
                high_risk_score=result.risk_score,
                model_name="Ours w/o SC",
            )
            metrics["constrained_max_weight"] = float(max_weight)
            metrics["blended_critic_ratio"] = float(critic_ratio)
            metrics["role_privilege_weight"] = float(
                fitted_model.weights["role_privilege_level"]
            )
            metrics["largest_final_weight"] = float(fitted_model.weights.max())
            metrics["training_time_seconds"] = training_time
            metrics["medium_threshold"] = thresholds["medium"]
            metrics["high_threshold"] = thresholds["high"]
            metrics_rows.append(metrics)

            for indicator, weight in fitted_model.weights.items():
                weight_rows.append(
                    {
                        "constrained_max_weight": float(max_weight),
                        "blended_critic_ratio": float(critic_ratio),
                        "indicator": indicator,
                        "weight": float(weight),
                    }
                )

    metrics_df = pd.DataFrame(metrics_rows).sort_values(
        ["constrained_max_weight", "blended_critic_ratio"]
    )
    weights_df = pd.DataFrame(weight_rows).sort_values(
        ["constrained_max_weight", "blended_critic_ratio", "indicator"]
    )
    metrics_path = results_dir / settings["metrics_file"]
    weights_path = results_dir / settings["weights_file"]
    metrics_df.to_csv(metrics_path, index=False)
    weights_df.to_csv(weights_path, index=False)
    _plot_heatmaps(metrics_df, figures_dir, settings["figure_name"])

    print(f"Saved CRITIC parameter sensitivity metrics: {metrics_path}")
    print(f"Saved CRITIC parameter sensitivity weights: {weights_path}")
    print(f"Saved figures: {figures_dir / settings['figure_name']}.png and .pdf")
    print("\nCRITIC cap and blending-ratio sensitivity:")
    print(
        metrics_df[
            [
                "constrained_max_weight",
                "blended_critic_ratio",
                "accuracy",
                "f1_macro",
                "auc_high_risk_ovr",
                "false_positive_rate_high",
                "false_negative_rate_high",
                "role_privilege_weight",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
