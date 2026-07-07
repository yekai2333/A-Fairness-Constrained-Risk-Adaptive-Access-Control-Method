from pathlib import Path
import sys

import pandas as pd
from sklearn.metrics import f1_score


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.metrics import evaluate_classification
from src.models import classify_risk_scores, fit_topsis_model, predict_topsis_model
from src.plot_style import grouped_metric_bars, save_figure


def _find_best_thresholds(risk_scores, labels, settings):
    rows = []
    for medium_threshold in settings["medium_candidates"]:
        for high_threshold in settings["high_candidates"]:
            if medium_threshold >= high_threshold:
                continue
            thresholds = {"medium": float(medium_threshold), "high": float(high_threshold)}
            predictions = classify_risk_scores(risk_scores, thresholds=thresholds)
            score = f1_score(labels, predictions, average="macro", zero_division=0)
            rows.append(
                {
                    "medium_threshold": float(medium_threshold),
                    "high_threshold": float(high_threshold),
                    "train_f1_macro": float(score),
                }
            )
    search_results = pd.DataFrame(rows).sort_values(
        ["train_f1_macro", "medium_threshold", "high_threshold"],
        ascending=[False, True, True],
    )
    return search_results.iloc[0].to_dict(), search_results


def _plot_calibration(metrics_df, figures_dir, figure_name):
    plot_metrics = ["accuracy", "f1_macro", "auc_high_risk_ovr"]
    labels = ["Accuracy", "Macro F1", "High-risk AUC"]
    fig, _ = grouped_metric_bars(
        metrics_df,
        "model",
        plot_metrics,
        labels,
        xlabel="Threshold strategy",
        title="Training-set threshold calibration",
        figsize=(8.5, 5),
        rotation=20,
    )
    save_figure(fig, figures_dir, figure_name)


def main():
    config = load_config()
    preprocessing = config["preprocessing"]
    settings = config["threshold_calibration"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    figures_dir = project_path(config["project"]["figures_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(processed_dir / preprocessing["train_file"])
    test = pd.read_csv(processed_dir / preprocessing["test_file"])
    strategy_metrics = pd.read_csv(results_dir / config["critic_diagnostics"]["metrics_file"])
    best_strategy = strategy_metrics.sort_values("f1_macro", ascending=False).iloc[0][
        "weight_strategy"
    ]

    fitted_model = fit_topsis_model(
        train,
        fuzzy_mode="it2fs",
        use_critic=True,
        use_time_decay=True,
        weight_strategy=best_strategy,
        config=config,
    )
    train_result = predict_topsis_model(train, fitted_model, config)
    test_result = predict_topsis_model(test, fitted_model, config)
    best_thresholds, search_results = _find_best_thresholds(
        train_result.risk_score,
        train["true_risk_label"],
        settings,
    )
    calibrated_thresholds = {
        "medium": best_thresholds["medium_threshold"],
        "high": best_thresholds["high_threshold"],
    }

    default_labels = classify_risk_scores(test_result.risk_score, config=config)
    calibrated_labels = classify_risk_scores(
        test_result.risk_score,
        config=config,
        thresholds=calibrated_thresholds,
    )
    metrics_rows = []
    for name, labels, thresholds in [
        ("Ours w/o SC (Default thresholds)", default_labels, config["risk_thresholds"]),
        ("Ours w/o SC (Macro-F1 calibrated)", calibrated_labels, calibrated_thresholds),
    ]:
        metrics = evaluate_classification(
            test["true_risk_label"],
            labels,
            execution_time_seconds=0.0,
            high_risk_score=test_result.risk_score,
            model_name=name,
        )
        metrics["weight_strategy"] = best_strategy
        metrics["medium_threshold"] = thresholds["medium"]
        metrics["high_threshold"] = thresholds["high"]
        metrics_rows.append(metrics)

    metrics_df = pd.DataFrame(metrics_rows)
    predictions = test[["request_id", "user_id", "true_risk_label"]].copy()
    predictions["risk_score"] = test_result.risk_score
    predictions["default_risk_level"] = default_labels
    predictions["calibrated_risk_level"] = calibrated_labels
    metrics_path = results_dir / settings["metrics_file"]
    predictions_path = results_dir / settings["predictions_file"]
    search_path = results_dir / "threshold_calibration_search.csv"
    metrics_df.to_csv(metrics_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    search_results.to_csv(search_path, index=False)
    _plot_calibration(metrics_df, figures_dir, settings["figure_name"])

    print(f"Selected CRITIC strategy from training diagnostics: {best_strategy}")
    print(
        "Selected thresholds on training data: "
        f"medium={calibrated_thresholds['medium']:.2f}, "
        f"high={calibrated_thresholds['high']:.2f}"
    )
    print(f"Saved calibration metrics: {metrics_path}")
    print(f"Saved threshold search: {search_path}")
    print(f"Saved predictions: {predictions_path}")
    print(f"Saved figures: {figures_dir / settings['figure_name']}.png and .pdf")
    print("\nThreshold calibration test results:")
    print(
        metrics_df[
            [
                "model",
                "weight_strategy",
                "medium_threshold",
                "high_threshold",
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
