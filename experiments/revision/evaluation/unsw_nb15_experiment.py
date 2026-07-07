from pathlib import Path
import sys
from time import perf_counter

import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split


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
from src.data_generator import INDICATOR_COLUMNS
from src.metrics import evaluate_classification, timed_call
from src.experiment_pipeline import (
    prediction_audit,
    run_fairness_experiment,
    serializable_joint_calibration,
    serializable_threshold_search,
)
from src.models import access_decisions, classify_risk_scores
from src.preprocess import fit_preprocessor, transform_dataset
from src.plot_style import grouped_metric_bars, save_figure
from src.unsw_nb15_mapper import map_unsw_nb15, summarize_unsw_mapping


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
    figure_models = [
        "Ours w/o SC",
        "Ours w/o SC (UNSW Macro-F1 calibrated)",
        "Ours w/o SC (UNSW security-first)",
        "Ours",
        "Logistic Regression",
        "Random Forest",
    ]
    plot_df = metrics_df[metrics_df["model"].isin(figure_models)].copy()
    plot_df["model"] = pd.Categorical(plot_df["model"], figure_models, ordered=True)
    plot_df = plot_df.sort_values("model")
    metrics = ["accuracy", "f1_macro", "auc_high_risk_ovr"]
    labels = ["Accuracy", "Macro F1", "High-risk AUC"]
    fig, _ = grouped_metric_bars(
        plot_df,
        "model",
        metrics,
        labels,
        xlabel="Method",
    )
    save_figure(fig, figures_dir, figure_name)


def _high_risk_fnr(labels, predictions):
    high_mask = labels.eq("high")
    return float(predictions.loc[high_mask].ne("high").mean())


def _search_thresholds(risk_scores, labels, settings, config):
    rows = []
    for medium_threshold in settings["medium_candidates"]:
        for high_threshold in settings["high_candidates"]:
            if medium_threshold >= high_threshold:
                continue
            thresholds = {
                "medium": float(medium_threshold),
                "high": float(high_threshold),
            }
            predictions = classify_risk_scores(
                risk_scores,
                config=config,
                thresholds=thresholds,
            )
            rows.append(
                {
                    "medium_threshold": float(medium_threshold),
                    "high_threshold": float(high_threshold),
                    "train_f1_macro": f1_score(
                        labels,
                        predictions,
                        average="macro",
                        zero_division=0,
                    ),
                    "train_high_risk_fnr": _high_risk_fnr(labels, predictions),
                }
            )
    search = pd.DataFrame(rows)
    macro_f1_selected = search.sort_values(
        ["train_f1_macro", "train_high_risk_fnr", "medium_threshold", "high_threshold"],
        ascending=[False, True, True, True],
    ).iloc[0]
    valid = search[search["train_high_risk_fnr"] <= settings["fnr_limit"]]
    if valid.empty:
        raise ValueError("No UNSW-NB15 thresholds satisfy the configured FNR limit")
    security_selected = valid.sort_values(
        ["train_f1_macro", "train_high_risk_fnr", "medium_threshold", "high_threshold"],
        ascending=[False, True, True, True],
    ).iloc[0]
    return (
        search,
        {
            "medium": float(macro_f1_selected["medium_threshold"]),
            "high": float(macro_f1_selected["high_threshold"]),
        },
        {
            "medium": float(security_selected["medium_threshold"]),
            "high": float(security_selected["high_threshold"]),
        },
    )


def main():
    config = load_config()
    settings = config["unsw_nb15_experiment"]
    comparison = config["baseline_comparison"]
    source_dir = project_path(settings["source_dir"])
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    figures_dir = project_path(config["project"]["figures_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv(source_dir / settings["train_source_file"], sep="\t")
    test_raw = pd.read_csv(source_dir / settings["test_source_file"], sep="\t")
    train_mapped = map_unsw_nb15(train_raw, "train")
    test_mapped = map_unsw_nb15(test_raw, "test")
    fairness_strata = (
        train_mapped["fairness_group"].astype(str)
        + "|"
        + train_mapped["true_risk_label"].astype(str)
    )
    fairness_train_raw, fairness_validation_raw = train_test_split(
        train_mapped,
        test_size=config["fairness"]["validation_ratio"],
        random_state=config["random_seed"],
        stratify=fairness_strata,
    )
    fairness_result = run_fairness_experiment(
        fairness_train_raw,
        fairness_validation_raw,
        test_mapped,
        config,
        metadata={"dataset": "UNSW-NB15", "label_source": "native_attack_category"},
    )
    mapping_statistics = summarize_unsw_mapping(train_mapped, test_mapped)
    artifacts = fit_preprocessor(train_mapped, config)
    train = transform_dataset(train_mapped, artifacts)
    test = transform_dataset(test_mapped, artifacts)
    label_indicator_profile = (
        pd.concat(
            [
                train.assign(split="train"),
                test.assign(split="test"),
            ],
            ignore_index=True,
        )
        .groupby(["split", "true_risk_label"])[INDICATOR_COLUMNS]
        .mean()
        .reset_index()
    )

    train_mapped.to_csv(processed_dir / settings["mapped_train_file"], index=False)
    test_mapped.to_csv(processed_dir / settings["mapped_test_file"], index=False)
    train.to_csv(processed_dir / settings["train_file"], index=False)
    test.to_csv(processed_dir / settings["test_file"], index=False)
    mapping_statistics.to_csv(results_dir / settings["mapping_statistics_file"], index=False)
    label_indicator_profile.to_csv(
        results_dir / settings["label_indicator_profile_file"],
        index=False,
    )
    fairness_audit = prediction_audit(
        fairness_result,
        ["request_id", "user_id", "fairness_group", "true_risk_label", "attack_category"],
        "fairness_group",
    )
    for filename, frame in [
        (settings["fairness_metrics_file"], fairness_result.metrics),
        (settings["fairness_group_metrics_file"], fairness_result.group_metrics),
        (settings["fairness_predictions_file"], fairness_audit),
        (
            settings["fairness_threshold_search_file"],
            serializable_threshold_search(fairness_result),
        ),
        (settings["fairness_tradeoff_file"], fairness_result.tradeoff),
        (
            "unsw_nb15_fairness_beta_rho_joint_validation.csv",
            serializable_joint_calibration(fairness_result),
        ),
    ]:
        frame.to_csv(results_dir / filename, index=False)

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
            _evaluate(test, prediction, inference_time, model_name, rule_training_time / len(rule_models))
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

    train_result = predict_rule_based_model(ours, train, config)
    threshold_search, macro_f1_thresholds, security_thresholds = _search_thresholds(
        train_result.risk_score,
        train["true_risk_label"],
        settings["calibration"],
        config,
    )
    threshold_search.to_csv(results_dir / settings["threshold_search_file"], index=False)
    for model_name, thresholds in [
        ("Ours w/o SC (UNSW Macro-F1 calibrated)", macro_f1_thresholds),
        ("Ours w/o SC (UNSW security-first)", security_thresholds),
    ]:
        calibrated_risk_level = classify_risk_scores(
            prediction.risk_score,
            config=config,
            thresholds=thresholds,
        )
        calibrated_prediction = type(prediction)(
            prediction.risk_score,
            calibrated_risk_level,
            access_decisions(calibrated_risk_level),
        )
        metrics_rows.append(
            _evaluate(
                test,
                calibrated_prediction,
                inference_time,
                model_name,
                ours_training_time,
            )
        )
        _record_prediction(predictions, model_name, calibrated_prediction)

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
            _evaluate(test, prediction, inference_time, model_name, ml_training_time / len(ml_models))
        )
        _record_prediction(predictions, model_name, prediction)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = results_dir / settings["metrics_file"]
    predictions_path = results_dir / settings["predictions_file"]
    metrics_df.to_csv(metrics_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    _plot_metrics(metrics_df, figures_dir, settings["figure_name"])

    print(f"Saved UNSW-NB15 mapped train/test: {processed_dir / settings['mapped_train_file']} and {processed_dir / settings['mapped_test_file']}")
    print(f"Saved UNSW-NB15 processed train/test: {processed_dir / settings['train_file']} and {processed_dir / settings['test_file']}")
    print(f"Saved UNSW-NB15 mapping statistics: {results_dir / settings['mapping_statistics_file']}")
    print(f"Saved UNSW-NB15 label-indicator profile: {results_dir / settings['label_indicator_profile_file']}")
    print(f"Saved UNSW-NB15 threshold search: {results_dir / settings['threshold_search_file']}")
    print(f"Saved UNSW-NB15 metrics: {metrics_path}")
    print(f"Saved UNSW-NB15 predictions: {predictions_path}")
    print(f"Saved figures: {figures_dir / settings['figure_name']}.png and .pdf")
    print("\nUNSW-NB15 baseline comparison:")
    print(f"Selected UNSW-NB15 Macro-F1 thresholds: {macro_f1_thresholds}")
    print(f"Selected UNSW-NB15 security-first thresholds: {security_thresholds}")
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
