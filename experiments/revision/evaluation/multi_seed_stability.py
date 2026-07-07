from copy import deepcopy
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import (
    fit_ml_baselines,
    fit_ours_model,
    fit_ours_supervised_calibration,
    predict_ml_baseline,
    predict_ours_supervised_calibration,
    predict_rule_based_model,
    traditional_riskbac,
)
from src.config import load_config, project_path
from src.data_generator import generate_labeled_dataset
from src.metrics import evaluate_classification, timed_call
from src.models import fit_topsis_model
from src.preprocess import (
    fit_preprocessor,
    stratified_group_split,
    transform_dataset,
)
from src.plot_style import display_labels, metric_color, paper_subplots, save_figure, style_axis
from src.recent_dynamic_baselines import (
    predict_recent_dynamic_baseline,
    fit_recent_dynamic_baselines,
)


MODEL_ORDER = [
    "Traditional RiskBAC",
    "Equal-weight TOPSIS",
    "Ours w/o SC",
    "Ours",
    "RBACE-IoT-style (2025)",
    "SC-RBAC adapted (2023)",
    "DR-TBAC adapted (2025)",
    "Logistic Regression",
    "Random Forest",
]


def _evaluate_prediction(test, prediction, inference_time, model_name, training_time):
    metrics = evaluate_classification(
        test["true_risk_label"],
        prediction.risk_level,
        inference_time,
        high_risk_score=prediction.risk_score,
        model_name=model_name,
    )
    metrics["training_time_seconds"] = training_time
    return metrics


def _run_seed(base_config, seed):
    config = deepcopy(base_config)
    config["random_seed"] = int(seed)
    dataset = generate_labeled_dataset(config)
    train_raw, test_raw = stratified_group_split(
        dataset,
        train_ratio=config["preprocessing"]["train_ratio"],
        random_seed=seed,
    )
    artifacts = fit_preprocessor(train_raw, config)
    train = transform_dataset(train_raw, artifacts)
    test = transform_dataset(test_raw, artifacts)
    rows = []

    prediction, inference_time = timed_call(traditional_riskbac, test, config)
    rows.append(
        _evaluate_prediction(
            test,
            prediction,
            inference_time,
            "Traditional RiskBAC",
            0.0,
        )
    )

    training_start = perf_counter()
    recent_models = fit_recent_dynamic_baselines(train, config)
    training_time = perf_counter() - training_start
    for model_name, model in recent_models.items():
        prediction, inference_time = timed_call(
            predict_recent_dynamic_baseline,
            model,
            test,
        )
        rows.append(
            _evaluate_prediction(
                test,
                prediction,
                inference_time,
                model_name,
                training_time / len(recent_models),
            )
        )

    training_start = perf_counter()
    equal_model = fit_topsis_model(
        train,
        fuzzy_mode="none",
        use_critic=False,
        use_time_decay=False,
        config=config,
    )
    training_time = perf_counter() - training_start
    prediction, inference_time = timed_call(
        predict_rule_based_model,
        equal_model,
        test,
        config,
    )
    rows.append(
        _evaluate_prediction(
            test,
            prediction,
            inference_time,
            "Equal-weight TOPSIS",
            training_time,
        )
    )

    training_start = perf_counter()
    ours_model = fit_ours_model(train, config)
    training_time = perf_counter() - training_start
    thresholds = {
        "medium": config["baseline_comparison"]["ours"]["medium_threshold"],
        "high": config["baseline_comparison"]["ours"]["high_threshold"],
    }
    prediction, inference_time = timed_call(
        predict_rule_based_model,
        ours_model,
        test,
        config,
        thresholds,
    )
    rows.append(
        _evaluate_prediction(
            test,
            prediction,
            inference_time,
            "Ours w/o SC",
            training_time,
        )
    )

    training_start = perf_counter()
    ours_sc_model = fit_ours_supervised_calibration(train, config)
    training_time = perf_counter() - training_start
    prediction, inference_time = timed_call(
        predict_ours_supervised_calibration,
        ours_sc_model,
        test,
        config,
    )
    rows.append(
        _evaluate_prediction(
            test,
            prediction,
            inference_time,
            "Ours",
            training_time,
        )
    )

    training_start = perf_counter()
    ml_models = fit_ml_baselines(train, config)
    training_time = perf_counter() - training_start
    for model_name, model in ml_models.items():
        prediction, inference_time = timed_call(predict_ml_baseline, model, test)
        rows.append(
            _evaluate_prediction(
                test,
                prediction,
                inference_time,
                model_name,
                training_time / len(ml_models),
            )
        )

    metrics = pd.DataFrame(rows)
    metrics["seed"] = int(seed)
    metrics["train_requests"] = len(train)
    metrics["test_requests"] = len(test)
    metrics["train_users"] = train["user_id"].nunique()
    metrics["test_users"] = test["user_id"].nunique()
    metrics["overlapping_users"] = len(
        set(train["user_id"]).intersection(test["user_id"])
    )
    return metrics


def _summarize(per_seed):
    metric_columns = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "auc_high_risk_ovr",
        "false_positive_rate_high",
        "false_negative_rate_high",
        "average_inference_time_ms",
        "training_time_seconds",
    ]
    summary = per_seed.groupby("model", sort=False)[metric_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    return summary.reset_index()


def _plot_stability(summary, figures_dir, figure_name):
    metrics = [
        ("accuracy", "Accuracy"),
        ("f1_macro", "Macro F1"),
        ("auc_high_risk_ovr", "High-risk AUC"),
        ("false_positive_rate_high", "High-risk FPR"),
        ("false_negative_rate_high", "High-risk FNR"),
    ]
    ordered = summary.set_index("model").reindex(MODEL_ORDER).reset_index()
    positions = np.arange(len(ordered))
    fig, axes = paper_subplots(2, 3, figsize=(15, 9))
    for index, (ax, (metric, label)) in enumerate(zip(axes.flat, metrics)):
        ax.bar(
            positions,
            ordered[f"{metric}_mean"],
            yerr=ordered[f"{metric}_std"],
            capsize=4,
            color=metric_color(label, index),
        )
        ax.set_xticks(positions)
        ax.set_xticklabels(display_labels(ordered["model"]), rotation=25, ha="right")
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel(label)
        style_axis(ax)
    axes[1, 2].axis("off")
    save_figure(fig, figures_dir, figure_name)


def main():
    config = load_config()
    settings = config["stability_experiment"]
    results_dir = project_path(config["project"]["results_dir"])
    figures_dir = project_path(config["project"]["figures_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    per_seed = pd.concat(
        [_run_seed(config, seed) for seed in settings["seeds"]],
        ignore_index=True,
    )
    per_seed["model"] = pd.Categorical(per_seed["model"], MODEL_ORDER, ordered=True)
    per_seed = per_seed.sort_values(["model", "seed"]).reset_index(drop=True)
    per_seed["model"] = per_seed["model"].astype(str)
    summary = _summarize(per_seed)
    summary["model"] = pd.Categorical(summary["model"], MODEL_ORDER, ordered=True)
    summary = summary.sort_values("model").reset_index(drop=True)
    summary["model"] = summary["model"].astype(str)

    per_seed_path = results_dir / settings["per_seed_file"]
    summary_path = results_dir / settings["summary_file"]
    per_seed.to_csv(per_seed_path, index=False)
    summary.to_csv(summary_path, index=False)
    _plot_stability(summary, figures_dir, settings["figure_name"])

    print(f"Saved per-seed stability metrics: {per_seed_path}")
    print(f"Saved stability summary: {summary_path}")
    print(f"Saved figures: {figures_dir / settings['figure_name']}.png and .pdf")
    print("\nMulti-seed stability summary:")
    print(
        summary[
            [
                "model",
                "accuracy_mean",
                "accuracy_std",
                "f1_macro_mean",
                "f1_macro_std",
                "auc_high_risk_ovr_mean",
                "auc_high_risk_ovr_std",
                "false_positive_rate_high_mean",
                "false_negative_rate_high_mean",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
