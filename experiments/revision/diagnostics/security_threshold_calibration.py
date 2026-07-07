from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.metrics import evaluate_classification
from src.models import classify_risk_scores, fit_topsis_model, predict_topsis_model
from src.plot_style import grouped_metric_bars, save_figure


def _high_risk_fnr(labels, predictions):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    high_mask = labels == "high"
    if not high_mask.any():
        raise ValueError("Cannot calculate high-risk FNR without high-risk samples")
    return float(np.mean(predictions[high_mask] != "high"))


def _search_thresholds(risk_scores, labels, settings):
    rows = []
    for medium_threshold in settings["medium_candidates"]:
        for high_threshold in settings["high_candidates"]:
            if medium_threshold >= high_threshold:
                continue
            thresholds = {"medium": float(medium_threshold), "high": float(high_threshold)}
            predictions = classify_risk_scores(risk_scores, thresholds=thresholds)
            rows.append(
                {
                    "medium_threshold": float(medium_threshold),
                    "high_threshold": float(high_threshold),
                    "train_f1_macro": float(
                        f1_score(labels, predictions, average="macro", zero_division=0)
                    ),
                    "train_high_risk_fnr": _high_risk_fnr(labels, predictions),
                }
            )
    return pd.DataFrame(rows)


def _select_best(search_results, fnr_limit=None):
    candidates = search_results
    if fnr_limit is not None:
        candidates = candidates[candidates["train_high_risk_fnr"] <= fnr_limit + 1e-12]
    if candidates.empty:
        raise ValueError(f"No threshold candidate satisfies high-risk FNR <= {fnr_limit}")
    return candidates.sort_values(
        ["train_f1_macro", "train_high_risk_fnr", "medium_threshold", "high_threshold"],
        ascending=[False, True, True, True],
    ).iloc[0]


def _plot_metrics(metrics_df, figures_dir, figure_name):
    metrics = ["accuracy", "f1_macro", "false_positive_rate_high", "false_negative_rate_high"]
    labels = ["Accuracy", "Macro F1", "High-risk FPR", "High-risk FNR"]
    fig, _ = grouped_metric_bars(
        metrics_df,
        "model",
        metrics,
        labels,
        xlabel="Threshold strategy",
        figsize=(10, 5.5),
        rotation=20,
    )
    save_figure(fig, figures_dir, figure_name)


def main():
    config = load_config()
    preprocessing = config["preprocessing"]
    calibration = config["threshold_calibration"]
    security = config["security_threshold_calibration"]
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
    search_results = _search_thresholds(
        train_result.risk_score,
        train["true_risk_label"],
        calibration,
    )

    strategies = [
        ("Ours w/o SC (Default thresholds)", config["risk_thresholds"], None),
    ]
    unconstrained = _select_best(search_results)
    strategies.append(
        (
            "Ours w/o SC (Macro-F1 calibrated)",
            {
                "medium": float(unconstrained["medium_threshold"]),
                "high": float(unconstrained["high_threshold"]),
            },
            None,
        )
    )
    for fnr_limit in security["fnr_limits"]:
        constrained = _select_best(search_results, fnr_limit=float(fnr_limit))
        strategies.append(
            (
                f"Ours w/o SC (Security-first FNR<={fnr_limit:.2f})",
                {
                    "medium": float(constrained["medium_threshold"]),
                    "high": float(constrained["high_threshold"]),
                },
                float(fnr_limit),
            )
        )

    metrics_rows = []
    predictions = test[["request_id", "user_id", "true_risk_label"]].copy()
    predictions["risk_score"] = test_result.risk_score
    for name, thresholds, fnr_limit in strategies:
        labels = classify_risk_scores(test_result.risk_score, thresholds=thresholds)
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
        metrics["training_fnr_limit"] = fnr_limit
        metrics_rows.append(metrics)
        predictions[f"{name}_risk_level"] = labels

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = results_dir / security["metrics_file"]
    predictions_path = results_dir / security["predictions_file"]
    search_path = results_dir / security["search_file"]
    metrics_df.to_csv(metrics_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    search_results.to_csv(search_path, index=False)
    _plot_metrics(metrics_df, figures_dir, security["figure_name"])

    print(f"Selected CRITIC strategy: {best_strategy}")
    print(f"Saved security calibration metrics: {metrics_path}")
    print(f"Saved security calibration search: {search_path}")
    print(f"Saved security calibration predictions: {predictions_path}")
    print(f"Saved figures: {figures_dir / security['figure_name']}.png and .pdf")
    print("\nSecurity-first threshold calibration test results:")
    print(
        metrics_df[
            [
                "model",
                "medium_threshold",
                "high_threshold",
                "training_fnr_limit",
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
