from pathlib import Path
import sys
from time import perf_counter

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import (
    fit_ml_baselines,
    fit_ours_supervised_calibration,
    fit_ours_model,
    fit_rule_based_models,
    predict_ours_supervised_calibration,
    predict_ml_baseline,
    predict_rule_based_model,
    traditional_riskbac,
)
from src.config import load_config, project_path
from src.data_generator import INDICATOR_COLUMNS
from src.metrics import evaluate_classification, timed_call
from src.preprocess import fit_preprocessor, stratified_group_split, transform_dataset
from src.plot_style import grouped_metric_bars, save_figure
from src.semi_real_mapper import map_cybersecurity_attacks, summarize_mapping


def _record_prediction(predictions, model_name, prediction):
    predictions[f"{model_name}_risk_score"] = prediction.risk_score
    predictions[f"{model_name}_risk_level"] = prediction.risk_level
    predictions[f"{model_name}_access_decision"] = prediction.access_decision


def _evaluate(test, prediction, inference_time, model_name, training_time):
    metrics = evaluate_classification(
        test["true_risk_label"],
        prediction.risk_level,
        inference_time,
        high_risk_score=prediction.risk_score,
        model_name=model_name,
    )
    metrics["training_time_seconds"] = training_time
    return metrics


def _plot_metrics(metrics_df, figures_dir, figure_name):
    plot_metrics = ["accuracy", "f1_macro", "auc_high_risk_ovr"]
    labels = ["Accuracy", "Macro F1", "High-risk AUC"]
    fig, _ = grouped_metric_bars(
        metrics_df,
        "model",
        plot_metrics,
        labels,
        xlabel="Method",
        title="Semi-real network-event validation",
    )
    save_figure(fig, figures_dir, figure_name)


def main():
    config = load_config()
    settings = config["semi_real_experiment"]
    preprocessing = config["preprocessing"]
    comparison = config["baseline_comparison"]
    data_dir = project_path(config["project"]["data_dir"])
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    figures_dir = project_path(config["project"]["figures_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(data_dir / settings["source_file"])
    mapped = map_cybersecurity_attacks(raw, config)
    mapping_statistics = summarize_mapping(mapped)
    label_indicator_profile = (
        mapped.groupby("true_risk_label")[INDICATOR_COLUMNS]
        .mean()
        .reset_index()
    )
    train_raw, test_raw = stratified_group_split(
        mapped,
        train_ratio=preprocessing["train_ratio"],
        random_seed=config["random_seed"],
    )
    artifacts = fit_preprocessor(train_raw, config)
    train = transform_dataset(train_raw, artifacts)
    test = transform_dataset(test_raw, artifacts)

    mapped.to_csv(processed_dir / settings["mapped_file"], index=False)
    train.to_csv(processed_dir / settings["train_file"], index=False)
    test.to_csv(processed_dir / settings["test_file"], index=False)
    mapping_statistics.to_csv(results_dir / settings["mapping_statistics_file"], index=False)
    label_indicator_profile.to_csv(
        results_dir / settings["label_indicator_profile_file"],
        index=False,
    )

    predictions = test[["request_id", "user_id", "true_risk_label"]].copy()
    metrics_rows = []

    prediction, inference_time = timed_call(traditional_riskbac, test, config)
    metrics_rows.append(_evaluate(test, prediction, inference_time, "Traditional RiskBAC", 0.0))
    _record_prediction(predictions, "Traditional RiskBAC", prediction)

    training_start = perf_counter()
    rule_models = fit_rule_based_models(train, config)
    rule_training_time = perf_counter() - training_start
    for model_name, model in rule_models.items():
        prediction, inference_time = timed_call(predict_rule_based_model, model, test, config)
        metrics_rows.append(
            _evaluate(
                test,
                prediction,
                inference_time,
                model_name,
                rule_training_time / len(rule_models),
            )
        )
        _record_prediction(predictions, model_name, prediction)

    training_start = perf_counter()
    ours = fit_ours_model(train, config)
    ours_training_time = perf_counter() - training_start
    ours_thresholds = {
        "medium": comparison["ours"]["medium_threshold"],
        "high": comparison["ours"]["high_threshold"],
    }
    prediction, inference_time = timed_call(
        predict_rule_based_model,
        ours,
        test,
        config,
        ours_thresholds,
    )
    metrics_rows.append(_evaluate(test, prediction, inference_time, "Ours w/o SC", ours_training_time))
    _record_prediction(predictions, "Ours w/o SC", prediction)

    training_start = perf_counter()
    ours_sc = fit_ours_supervised_calibration(train, config)
    ours_sc_training_time = perf_counter() - training_start
    prediction, inference_time = timed_call(
        predict_ours_supervised_calibration,
        ours_sc,
        test,
        config,
    )
    metrics_rows.append(_evaluate(test, prediction, inference_time, "Ours", ours_sc_training_time))
    _record_prediction(predictions, "Ours", prediction)

    training_start = perf_counter()
    ml_models = fit_ml_baselines(train, config)
    ml_training_time = perf_counter() - training_start
    for model_name, model in ml_models.items():
        prediction, inference_time = timed_call(predict_ml_baseline, model, test)
        metrics_rows.append(
            _evaluate(
                test,
                prediction,
                inference_time,
                model_name,
                ml_training_time / len(ml_models),
            )
        )
        _record_prediction(predictions, model_name, prediction)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = results_dir / settings["metrics_file"]
    predictions_path = results_dir / settings["predictions_file"]
    metrics_df.to_csv(metrics_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    _plot_metrics(metrics_df, figures_dir, settings["figure_name"])

    print(f"Saved mapped semi-real data: {processed_dir / settings['mapped_file']}")
    print(f"Saved semi-real train/test: {processed_dir / settings['train_file']} and {processed_dir / settings['test_file']}")
    print(f"Saved mapping statistics: {results_dir / settings['mapping_statistics_file']}")
    print(f"Saved label-indicator profile: {results_dir / settings['label_indicator_profile_file']}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved predictions: {predictions_path}")
    print(f"Saved figures: {figures_dir / settings['figure_name']}.png and .pdf")
    print("\nSemi-real baseline comparison:")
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


if __name__ == "__main__":
    main()
