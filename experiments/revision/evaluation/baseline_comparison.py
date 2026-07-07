from pathlib import Path
import sys
from time import perf_counter

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import (
    fit_ml_baselines,
    fit_ours_model,
    fit_ours_supervised_calibration,
    fit_rule_based_models,
    predict_ml_baseline,
    predict_ours_supervised_calibration,
    predict_rule_based_model,
    traditional_riskbac,
)
from src.config import load_config, project_path
from src.metrics import evaluate_classification, timed_call
from src.plot_style import grouped_metric_bars, save_figure
from src.recent_dynamic_baselines import (
    fit_recent_dynamic_baselines,
    predict_recent_dynamic_baseline,
)


def _record_prediction(predictions, model_name, prediction):
    predictions[f"{model_name}_risk_score"] = prediction.risk_score
    predictions[f"{model_name}_risk_level"] = prediction.risk_level
    predictions[f"{model_name}_access_decision"] = prediction.access_decision


def _plot_metrics(metrics_df, figures_dir, figure_name):
    figure_excluded_models = {
        "Ours (Raw CRITIC)",
        "Ours w/o SC",
    }
    plot_df = metrics_df[~metrics_df["model"].isin(figure_excluded_models)].copy()
    plot_metrics = ["accuracy", "f1_macro", "auc_high_risk_ovr"]
    labels = ["Accuracy", "Macro F1", "High-risk AUC"]
    fig, _ = grouped_metric_bars(
        plot_df,
        "model",
        plot_metrics,
        labels,
        xlabel="Method",
        figsize=(15, 6.5),
    )
    save_figure(fig, figures_dir, figure_name)


def main():
    config = load_config()
    settings = config["preprocessing"]
    comparison = config["baseline_comparison"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    figures_dir = project_path(config["project"]["figures_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(processed_dir / settings["train_file"])
    test = pd.read_csv(processed_dir / settings["test_file"])
    predictions = test[["request_id", "user_id", "true_risk_label"]].copy()
    metrics_rows = []

    traditional_prediction, inference_time = timed_call(traditional_riskbac, test, config)
    traditional_metrics = evaluate_classification(
        test["true_risk_label"],
        traditional_prediction.risk_level,
        inference_time,
        high_risk_score=traditional_prediction.risk_score,
        model_name="Traditional RiskBAC",
    )
    traditional_metrics["training_time_seconds"] = 0.0
    metrics_rows.append(traditional_metrics)
    _record_prediction(predictions, "Traditional RiskBAC", traditional_prediction)

    training_start = perf_counter()
    fitted_recent_models = fit_recent_dynamic_baselines(train, config)
    recent_training_time = perf_counter() - training_start
    for model_name, fitted_model in fitted_recent_models.items():
        prediction, inference_time = timed_call(
            predict_recent_dynamic_baseline,
            fitted_model,
            test,
        )
        metrics = evaluate_classification(
            test["true_risk_label"],
            prediction.risk_level,
            inference_time,
            high_risk_score=prediction.risk_score,
            model_name=model_name,
        )
        metrics["training_time_seconds"] = recent_training_time / len(fitted_recent_models)
        metrics_rows.append(metrics)
        _record_prediction(predictions, model_name, prediction)

    training_start = perf_counter()
    fitted_rule_models = fit_rule_based_models(train, config)
    rule_training_time = perf_counter() - training_start
    for model_name, fitted_model in fitted_rule_models.items():
        prediction, inference_time = timed_call(
            predict_rule_based_model,
            fitted_model,
            test,
            config,
        )
        metrics = evaluate_classification(
            test["true_risk_label"],
            prediction.risk_level,
            inference_time,
            high_risk_score=prediction.risk_score,
            model_name=model_name,
        )
        metrics["training_time_seconds"] = rule_training_time / len(fitted_rule_models)
        metrics_rows.append(metrics)
        _record_prediction(predictions, model_name, prediction)

    ours_training_start = perf_counter()
    fitted_ours = fit_ours_model(train, config)
    ours_training_time = perf_counter() - ours_training_start
    ours_thresholds = {
        "medium": comparison["ours"]["medium_threshold"],
        "high": comparison["ours"]["high_threshold"],
    }
    ours_prediction, inference_time = timed_call(
        predict_rule_based_model,
        fitted_ours,
        test,
        config,
        ours_thresholds,
    )
    ours_metrics = evaluate_classification(
        test["true_risk_label"],
        ours_prediction.risk_level,
        inference_time,
        high_risk_score=ours_prediction.risk_score,
        model_name="Ours w/o SC",
    )
    ours_metrics["training_time_seconds"] = ours_training_time
    metrics_rows.append(ours_metrics)
    _record_prediction(predictions, "Ours w/o SC", ours_prediction)

    ours_sc_training_start = perf_counter()
    fitted_ours_sc = fit_ours_supervised_calibration(train, config)
    ours_sc_training_time = perf_counter() - ours_sc_training_start
    ours_sc_prediction, inference_time = timed_call(
        predict_ours_supervised_calibration,
        fitted_ours_sc,
        test,
        config,
    )
    ours_sc_metrics = evaluate_classification(
        test["true_risk_label"],
        ours_sc_prediction.risk_level,
        inference_time,
        high_risk_score=ours_sc_prediction.risk_score,
        model_name="Ours",
    )
    ours_sc_metrics["training_time_seconds"] = ours_sc_training_time
    metrics_rows.append(ours_sc_metrics)
    _record_prediction(predictions, "Ours", ours_sc_prediction)

    training_start = perf_counter()
    fitted_ml_models = fit_ml_baselines(train, config)
    ml_training_time = perf_counter() - training_start
    for model_name, fitted_model in fitted_ml_models.items():
        prediction, inference_time = timed_call(predict_ml_baseline, fitted_model, test)
        metrics = evaluate_classification(
            test["true_risk_label"],
            prediction.risk_level,
            inference_time,
            high_risk_score=prediction.risk_score,
            model_name=model_name,
        )
        metrics["training_time_seconds"] = ml_training_time / len(fitted_ml_models)
        metrics_rows.append(metrics)
        _record_prediction(predictions, model_name, prediction)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = results_dir / comparison["metrics_file"]
    predictions_path = results_dir / comparison["predictions_file"]
    metrics_df.to_csv(metrics_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    _plot_metrics(metrics_df, figures_dir, comparison["figure_name"])

    print(f"Saved metrics: {metrics_path}")
    print(f"Saved predictions: {predictions_path}")
    print(f"Saved figures: {figures_dir / comparison['figure_name']}.png and .pdf")
    print("\nBaseline comparison:")
    display_columns = [
        "model",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "auc_high_risk_ovr",
        "false_positive_rate_high",
        "false_negative_rate_high",
        "average_inference_time_ms",
    ]
    print(metrics_df[display_columns].round(6).to_string(index=False))
    print("\nNote: XGBoost was skipped because the optional xgboost package is not installed.")


if __name__ == "__main__":
    main()
