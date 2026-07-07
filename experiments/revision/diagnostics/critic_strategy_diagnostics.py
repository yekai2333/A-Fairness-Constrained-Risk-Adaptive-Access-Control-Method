from pathlib import Path
import sys
from time import perf_counter

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.metrics import evaluate_classification, timed_call
from src.models import fit_topsis_model, predict_topsis_model
from src.plot_style import grouped_metric_bars, save_figure


STRATEGIES = {
    "Raw CRITIC": "raw",
    "Constrained CRITIC": "constrained",
    "Blended CRITIC": "blended",
    "Ours w/o SC": "constrained_blended",
}


def _plot_metrics(metrics_df, figures_dir, figure_name):
    plot_metrics = ["accuracy", "f1_macro", "auc_high_risk_ovr"]
    labels = ["Accuracy", "Macro F1", "High-risk AUC"]
    fig, _ = grouped_metric_bars(
        metrics_df,
        "model",
        plot_metrics,
        labels,
        xlabel="CRITIC weight strategy",
        title="CRITIC weight-strategy diagnostics",
        figsize=(10, 5.5),
        rotation=20,
    )
    save_figure(fig, figures_dir, figure_name)


def main():
    config = load_config()
    preprocessing = config["preprocessing"]
    settings = config["critic_diagnostics"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    figures_dir = project_path(config["project"]["figures_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(processed_dir / preprocessing["train_file"])
    test = pd.read_csv(processed_dir / preprocessing["test_file"])
    predictions = test[["request_id", "user_id", "true_risk_label"]].copy()
    metrics_rows = []
    weight_rows = []

    for display_name, strategy in STRATEGIES.items():
        training_start = perf_counter()
        fitted_model = fit_topsis_model(
            train,
            fuzzy_mode="it2fs",
            use_critic=True,
            use_time_decay=True,
            weight_strategy=strategy,
            config=config,
        )
        training_time = perf_counter() - training_start
        result, inference_time = timed_call(predict_topsis_model, test, fitted_model, config)
        metrics = evaluate_classification(
            test["true_risk_label"],
            result.risk_level,
            inference_time,
            high_risk_score=result.risk_score,
            model_name=display_name,
        )
        metrics["weight_strategy"] = strategy
        metrics["training_time_seconds"] = training_time
        metrics_rows.append(metrics)
        predictions[f"{display_name}_risk_score"] = result.risk_score
        predictions[f"{display_name}_risk_level"] = result.risk_level
        for indicator, weight in fitted_model.weights.items():
            weight_rows.append(
                {
                    "model": display_name,
                    "weight_strategy": strategy,
                    "indicator": indicator,
                    "weight": float(weight),
                }
            )

    metrics_df = pd.DataFrame(metrics_rows)
    weights_df = pd.DataFrame(weight_rows)
    metrics_path = results_dir / settings["metrics_file"]
    weights_path = results_dir / settings["weights_file"]
    predictions_path = results_dir / settings["predictions_file"]
    metrics_df.to_csv(metrics_path, index=False)
    weights_df.to_csv(weights_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    _plot_metrics(metrics_df, figures_dir, settings["figure_name"])

    print(f"Saved CRITIC strategy metrics: {metrics_path}")
    print(f"Saved CRITIC strategy weights: {weights_path}")
    print(f"Saved CRITIC strategy predictions: {predictions_path}")
    print(f"Saved figures: {figures_dir / settings['figure_name']}.png and .pdf")
    print("\nCRITIC strategy diagnostics:")
    print(
        metrics_df[
            [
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
    print("\nWeights:")
    print(
        weights_df.pivot(index="indicator", columns="model", values="weight")
        .round(6)
        .to_string()
    )


if __name__ == "__main__":
    main()
