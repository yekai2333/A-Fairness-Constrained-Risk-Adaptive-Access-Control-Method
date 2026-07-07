"""Fairness algorithm baselines on the three fixed-seed main datasets."""

from pathlib import Path
import argparse
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import EqualizedOdds, ExponentiatedGradient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.revision.evaluation.risk_baseline_main_experiment import _splits
from src.baselines import (
    BaselinePrediction,
    _ours_calibration_features,
    predict_rule_based_model,
)
from src.config import load_config, project_path
from src.experiment_pipeline import run_fairness_experiment
from src.fairness import group_fairness_metrics
from src.metrics import evaluate_classification
from src.models import access_decisions
from src.recent_fairness_baselines import (
    FairAdaBoostClassifier,
    FairC45Classifier,
    RUGDMCClassifier,
    select_recent_fair_model,
)


def _labels_from_high(base_probabilities, high_prediction):
    labels = base_probabilities[["low", "medium"]].idxmax(axis=1)
    labels.loc[np.asarray(high_prediction, dtype=bool)] = "high"
    labels.name = "predicted_risk_label"
    return labels


def _prediction(base, high_prediction, high_score=None):
    labels = _labels_from_high(base.class_probabilities, high_prediction)
    return BaselinePrediction(
        risk_score=base.risk_score if high_score is None else high_score,
        risk_level=labels,
        access_decision=access_decisions(labels),
        class_probabilities=base.class_probabilities,
    )


def _evaluate(test, prediction, method, elapsed):
    row = evaluate_classification(
        test["true_risk_label"],
        prediction.risk_level,
        elapsed,
        high_risk_score=prediction.risk_score,
        model_name=method,
    )
    fairness, per_group = group_fairness_metrics(
        test["true_risk_label"],
        prediction.risk_level,
        test["fairness_group"],
        prediction.access_decision,
    )
    row.update(fairness)
    per_group.insert(0, "method", method)
    return row, per_group


def _binary_features(result, frame):
    ours = predict_rule_based_model(
        result.fitted_model.ours_model,
        frame,
    )
    return _ours_calibration_features(frame, ours)


def _reweighing_weights(labels, groups):
    frame = pd.DataFrame(
        {"label": np.asarray(labels, dtype=int), "group": groups.astype(str)}
    )
    total = len(frame)
    label_counts = frame["label"].value_counts()
    group_counts = frame["group"].value_counts()
    joint_counts = frame.groupby(["group", "label"]).size()
    return np.asarray(
        [
            group_counts[group] * label_counts[label]
            / (total * joint_counts.loc[(group, label)])
            for group, label in zip(frame["group"], frame["label"])
        ]
    )


def _binary_logistic(seed):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        ),
    )


def _reject_option_thresholds(validation, validation_base):
    _, per_group = group_fairness_metrics(
        validation["true_risk_label"],
        validation_base.risk_level,
        validation["fairness_group"],
    )
    thresholds = {
        str(group): 0.5
        for group in validation["fairness_group"].astype(str).unique()
    }
    if not per_group.empty:
        valid_fnr = per_group.dropna(subset=["fnr"])
        valid_fpr = per_group.dropna(subset=["fpr"])
        if not valid_fnr.empty:
            thresholds[str(valid_fnr.sort_values("fnr").iloc[-1]["group"])] = 0.4
        if not valid_fpr.empty:
            thresholds[str(valid_fpr.sort_values("fpr").iloc[-1]["group"])] = 0.6
    return thresholds


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+")
    return parser.parse_args()


def main():
    args = _parse_args()
    config = load_config()
    settings = config["fairness_baseline_comparison"]
    config["random_seed"] = 42
    config["supervised_calibration"]["type"] = "hist_gradient_boosting"
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    group_frames = []
    selection_rows = []

    risk_settings = config["risk_baseline_main_experiment"]
    datasets = args.datasets or settings["datasets"]
    for dataset in datasets:
        train_raw, validation_raw, test_raw = _splits(
            dataset, config, processed_dir, risk_settings
        )
        result = run_fairness_experiment(
            train_raw,
            validation_raw,
            test_raw,
            config,
            metadata={"dataset": dataset},
        )
        train = result.train
        validation = result.validation
        test = result.test
        train_x = _binary_features(result, train)
        validation_x = _binary_features(result, validation)
        test_x = _binary_features(result, test)
        train_y = train["true_risk_label"].eq("high").astype(int)
        validation_y = validation["true_risk_label"].eq("high").astype(int)

        methods = [
            (
                "No fairness",
                result.base_prediction,
                result.base_inference_time_seconds,
            )
        ]

        start = perf_counter()
        reweighed = _binary_logistic(config["random_seed"])
        weights = _reweighing_weights(train_y, train["fairness_group"])
        reweighed.fit(
            train_x,
            train_y,
            logisticregression__sample_weight=weights,
        )
        scores = pd.Series(
            reweighed.predict_proba(test_x)[:, 1],
            index=test.index,
        )
        methods.append(
            (
                "Reweighing",
                _prediction(result.base_prediction, scores.ge(0.5), scores),
                perf_counter() - start,
            )
        )

        start = perf_counter()
        unconstrained = _binary_logistic(config["random_seed"])
        unconstrained.fit(train_x, train_y)
        try:
            threshold_optimizer = ThresholdOptimizer(
                estimator=unconstrained,
                constraints="equalized_odds",
                objective="balanced_accuracy_score",
                prefit=True,
                predict_method="predict_proba",
                grid_size=int(settings["threshold_optimizer_grid_size"]),
            )
            threshold_optimizer.fit(
                validation_x,
                validation_y,
                sensitive_features=validation["fairness_group"].astype(str),
            )
            threshold_prediction = threshold_optimizer.predict(
                test_x,
                sensitive_features=test["fairness_group"].astype(str),
                random_state=config["random_seed"],
            )
            methods.append(
                (
                    "ThresholdOptimizer (EO)",
                    _prediction(result.base_prediction, threshold_prediction),
                    perf_counter() - start,
                )
            )
        except ValueError as error:
            metric_rows.append(
                {
                    "dataset": dataset,
                    "model": "ThresholdOptimizer (EO)",
                    "status": f"not_applicable: {error}",
                }
            )

        start = perf_counter()
        reduction_estimator = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=config["random_seed"],
        )
        reduction = ExponentiatedGradient(
            reduction_estimator,
            constraints=EqualizedOdds(),
            eps=float(settings["reductions_epsilon"]),
            max_iter=int(settings["reductions_max_iter"]),
        )
        try:
            reduction.fit(
                train_x,
                train_y,
                sensitive_features=train["fairness_group"].astype(str),
            )
            reduction_prediction = reduction.predict(
                test_x,
                random_state=config["random_seed"],
            )
            methods.append(
                (
                    "Reductions-based EO",
                    _prediction(result.base_prediction, reduction_prediction),
                    perf_counter() - start,
                )
            )
        except ValueError as error:
            metric_rows.append(
                {
                    "dataset": dataset,
                    "model": "Reductions-based EO",
                    "status": f"not_applicable: {error}",
                }
            )

        start = perf_counter()
        validation_base = result.fitted_model
        validation_prediction = result.base_prediction
        # Recompute validation prediction with the already fitted calibrator.
        from src.baselines import predict_ours_supervised_calibration

        validation_prediction = predict_ours_supervised_calibration(
            validation_base,
            validation,
            config,
        )
        reject_thresholds = _reject_option_thresholds(
            validation,
            validation_prediction,
        )
        test_thresholds = test["fairness_group"].astype(str).map(
            reject_thresholds
        )
        reject_high = result.base_prediction.risk_score.ge(test_thresholds)
        methods.append(
            (
                "Reject Option (multi-group style)",
                _prediction(result.base_prediction, reject_high),
                perf_counter() - start,
            )
        )

        methods.append(
            (
                "Proposed randomized EO",
                result.fair_prediction,
                result.fairness_time_seconds,
            )
        )

        recent = settings.get("recent_methods", {})
        recent_specs = [
            (
                "FAB adapted (2024)",
                [
                    (
                        f"lambda={value}",
                        lambda value=value: FairAdaBoostClassifier(
                            n_estimators=int(recent.get("fab_estimators", 50)),
                            fairness_weight=float(value),
                            seed=config["random_seed"],
                        ),
                    )
                    for value in recent.get(
                        "fab_fairness_weights", [0.25, 0.5, 1.0]
                    )
                ],
                int(recent.get("fab_maximum_samples", 100000)),
            ),
            (
                "Fair-C4.5 adapted (2024)",
                [
                    (
                        f"alpha={value}",
                        lambda value=value: FairC45Classifier(
                            max_depth=int(recent.get("fair_c45_max_depth", 5)),
                            min_samples_leaf=int(
                                recent.get("fair_c45_min_samples_leaf", 100)
                            ),
                            fairness_weight=float(value),
                        ),
                    )
                    for value in recent.get(
                        "fair_c45_weights", [0.25, 0.5, 1.0]
                    )
                ],
                int(recent.get("fair_c45_maximum_samples", 50000)),
            ),
            (
                "RUG-DMC adapted (2025)",
                [
                    (
                        f"epsilon={value}",
                        lambda value=value: RUGDMCClassifier(
                            max_rules=int(recent.get("rug_max_rules", 60)),
                            max_depth=int(recent.get("rug_max_depth", 4)),
                            penalty=float(recent.get("rug_penalty", 0.02)),
                            epsilon=float(value),
                            maximum_samples=int(
                                recent.get("rug_maximum_samples", 6000)
                            ),
                            seed=config["random_seed"],
                        ),
                    )
                    for value in recent.get(
                        "rug_epsilon_values", [0.02, 0.05, 0.10]
                    )
                ],
                int(recent.get("rug_training_pool", 50000)),
            ),
        ]
        rng = np.random.default_rng(config["random_seed"])
        for method_name, constructors, maximum_samples in recent_specs:
            start = perf_counter()
            if len(train_y) > maximum_samples:
                strata = (
                    train["fairness_group"].astype(str)
                    + "|"
                    + train_y.astype(str)
                )
                sampled = []
                for stratum in strata.unique():
                    indices = np.flatnonzero(strata.to_numpy() == stratum)
                    quota = max(
                        1,
                        int(round(maximum_samples * len(indices) / len(train_y))),
                    )
                    sampled.extend(
                        rng.choice(
                            indices,
                            min(quota, len(indices)),
                            replace=False,
                        )
                    )
                sampled = np.asarray(sampled, dtype=int)
            else:
                sampled = np.arange(len(train_y))
            try:
                recent_model, selected_name, records = select_recent_fair_model(
                    constructors,
                    train_x.iloc[sampled],
                    train_y.iloc[sampled],
                    train["fairness_group"].iloc[sampled],
                    validation_x,
                    validation_y,
                    validation["fairness_group"],
                )
                training_elapsed = perf_counter() - start
                inference_start = perf_counter()
                recent_scores = pd.Series(
                    recent_model.predict_proba(test_x)[:, 1],
                    index=test.index,
                )
                inference_elapsed = perf_counter() - inference_start
                methods.append(
                    (
                        method_name,
                        _prediction(
                            result.base_prediction,
                            recent_scores.ge(0.5),
                            recent_scores,
                        ),
                        inference_elapsed,
                    )
                )
                for record in records:
                    selection_rows.append(
                        {
                            "dataset": dataset,
                            "model": method_name,
                            "selected": record["candidate"] == selected_name,
                            "training_samples": len(sampled),
                            "training_time_seconds": training_elapsed,
                            **record,
                        }
                    )
            except (RuntimeError, ValueError) as error:
                metric_rows.append(
                    {
                        "dataset": dataset,
                        "model": method_name,
                        "status": f"not_applicable: {error}",
                    }
                )

        for method, prediction, elapsed in methods:
            metrics, groups = _evaluate(
                test, prediction, method, elapsed
            )
            metrics["dataset"] = dataset
            metrics["status"] = "completed"
            if method == "Proposed randomized EO":
                proposed_metadata = result.metrics.loc[
                    result.metrics["model"].eq("Proposed with fairness")
                ].iloc[0]
                for column in [
                    "fairness_applied",
                    "fairness_fallback_reason",
                    "fairness_method",
                    "randomized_mixing_strength",
                    "fairness_constraint_mode",
                    "fairness_security_bound",
                    "selected_beta",
                    "selected_fnr_limit",
                    "validation_fairness_loss_before",
                    "validation_fairness_loss_after",
                ]:
                    metrics[column] = proposed_metadata.get(column)
            metric_rows.append(metrics)
            groups.insert(0, "dataset", dataset)
            group_frames.append(groups)
        print(f"Completed fairness baselines: {dataset}")

    metrics = pd.DataFrame(metric_rows)
    group_metrics = pd.concat(group_frames, ignore_index=True)
    targeted_run = args.datasets is not None
    targeted_name = "_".join(
        dataset.lower().replace("-", "_") for dataset in datasets
    )
    targeted_lanl = datasets == ["LANL"]
    metrics_filename = (
        f"{targeted_name}_fairness_baseline_metrics.csv"
        if targeted_run
        else settings["metrics_file"]
    )
    groups_filename = (
        f"{targeted_name}_fairness_baseline_group_metrics.csv"
        if targeted_run
        else settings["group_metrics_file"]
    )
    metrics_path = results_dir / metrics_filename
    groups_path = results_dir / groups_filename
    metrics.to_csv(metrics_path, index=False)
    group_metrics.to_csv(groups_path, index=False)
    selection_path = results_dir / settings.get(
        "recent_selection_file",
        "recent_fairness_baseline_selection.csv",
    )
    pd.DataFrame(selection_rows).to_csv(selection_path, index=False)
    if targeted_lanl:
        main_methods = metrics[
            metrics["model"].isin(
                ["No fairness", "Proposed randomized EO"]
            )
        ]
        main_methods.to_csv(
            results_dir / "lanl_fairness_main_metrics.csv",
            index=False,
        )
    print(f"Saved: {metrics_path}")
    print(f"Saved: {groups_path}")
    print(f"Saved: {selection_path}")
    print(
        metrics.reindex(
            columns=[
                "dataset",
                "model",
                "status",
                "f1_macro",
                "auc_high_risk_ovr",
                "false_negative_rate_high",
                "delta_fpr",
                "delta_fnr",
                "equalized_odds_difference",
            ]
        )[
            [
                "dataset",
                "model",
                "status",
                "f1_macro",
                "auc_high_risk_ovr",
                "false_negative_rate_high",
                "delta_fpr",
                "delta_fnr",
                "equalized_odds_difference",
            ]
        ].round(6).to_string(index=False)
    )


if __name__ == "__main__":
    main()
