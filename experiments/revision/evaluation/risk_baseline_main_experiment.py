"""Risk-identification baseline comparison on the three target datasets."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import (
    fit_ml_baselines,
    fit_rule_based_models,
    predict_ml_baseline,
    predict_rule_based_model,
    traditional_riskbac,
)
from src.casas_mapper import (
    aggregate_casas_windows,
    chronological_three_way_split,
)
from src.config import load_config, project_path
from src.experiment_pipeline import run_fairness_experiment
from src.lanl_auth_mapper import (
    assign_lanl_fairness_group,
    chronological_split,
    grouped_day_three_way_split,
)
from src.metrics import evaluate_classification, timed_call
from src.models import access_decisions, classify_risk_scores
from src.recent_dynamic_baselines import (
    DRTBAC_NAME,
    IFTAC_NAME,
    SCRBAC_NAME,
    fit_recent_dynamic_baselines,
    predict_recent_dynamic_baseline,
)
from src.risk_threshold_calibration import calibrate_risk_thresholds


def _stratified_split(frame, validation_ratio, seed):
    strata = (
        frame["fairness_group"].astype(str)
        + "|"
        + frame["true_risk_label"].astype(str)
    )
    return train_test_split(
        frame,
        test_size=validation_ratio,
        random_state=seed,
        stratify=strata,
    )


def _splits(dataset, config, processed_dir, settings):
    validation_ratio = config["fairness"]["validation_ratio"]
    if dataset == "CASAS":
        casas = config["casas_experiment"]
        mapped = pd.read_csv(processed_dir / casas["mapped_file"])
        windowed = aggregate_casas_windows(
            mapped,
            window_seconds=settings["casas_window_seconds"],
        )
        return chronological_three_way_split(
            windowed,
            casas["train_ratio"],
            casas["validation_ratio"],
        )
    if dataset == "UNSW-NB15":
        unsw = config["unsw_nb15_experiment"]
        pool = pd.read_csv(processed_dir / unsw["mapped_train_file"])
        test = pd.read_csv(processed_dir / unsw["mapped_test_file"])
        train, validation = _stratified_split(
            pool, validation_ratio, config["random_seed"]
        )
        return train, validation, test
    if dataset == "LANL":
        lanl = config["lanl_auth_experiment"]
        mapped = pd.read_csv(processed_dir / lanl["mapped_file"])
        train, validation, test = grouped_day_three_way_split(
            mapped,
            lanl["train_ratio"],
            validation_ratio,
            config["random_seed"],
            config["fairness"]["min_group_class_samples"],
        )
        return train, validation, test
    raise ValueError(dataset)


def _metrics(test, prediction, elapsed, model, training_time):
    row = evaluate_classification(
        test["true_risk_label"],
        prediction.risk_level,
        elapsed,
        high_risk_score=prediction.risk_score,
        model_name=model,
    )
    row["training_time_seconds"] = training_time
    return row


def _calibrated_prediction(prediction, thresholds, config):
    labels = classify_risk_scores(
        prediction.risk_score,
        config=config,
        thresholds=thresholds,
    )
    return type(prediction)(
        prediction.risk_score,
        labels,
        access_decisions(labels),
        prediction.class_probabilities,
    )


def _select_thresholds(validation_prediction, validation, settings, config):
    return calibrate_risk_thresholds(
        validation_prediction.risk_score,
        validation["true_risk_label"],
        config,
        settings["medium_threshold_candidates"],
        settings["high_threshold_candidates"],
        settings["validation_fnr_limit"],
        enforce_fnr_limit=bool(settings["enforce_validation_fnr_limit"]),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["CASAS", "UNSW-NB15", "LANL"],
    )
    args = parser.parse_args()
    config = load_config()
    settings = config["risk_baseline_main_experiment"]
    config["random_seed"] = 42
    config["supervised_calibration"]["type"] = settings["calibration_type"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    datasets = args.datasets or settings["datasets"]
    for dataset in datasets:
        train_raw, validation_raw, test_raw = _splits(
            dataset, config, processed_dir, settings
        )
        proposed = run_fairness_experiment(
            train_raw,
            validation_raw,
            test_raw,
            config,
            metadata={"dataset": dataset},
        )
        train = proposed.train
        test = proposed.test

        validation_prediction = traditional_riskbac(
            proposed.validation, config
        )
        thresholds, _, threshold_feasible = _select_thresholds(
            validation_prediction,
            proposed.validation,
            settings,
            config,
        )
        raw_prediction, elapsed = timed_call(
            traditional_riskbac, test, config
        )
        prediction = _calibrated_prediction(
            raw_prediction, thresholds, config
        )
        row = _metrics(
            test, prediction, elapsed, "Traditional RiskBAC", 0.0
        )
        row["dataset"] = dataset
        row["medium_threshold"] = thresholds["medium"]
        row["high_threshold"] = thresholds["high"]
        row["threshold_security_feasible"] = threshold_feasible
        rows.append(row)

        start = perf_counter()
        fitted_rules = fit_rule_based_models(train, config)
        rule_training_time = perf_counter() - start
        selected_rules = [
            "Equal-weight TOPSIS",
            "T1FS-TOPSIS",
            "CRITIC-TOPSIS without time decay",
        ]
        for model_name in selected_rules:
            validation_prediction = predict_rule_based_model(
                fitted_rules[model_name],
                proposed.validation,
                config,
            )
            thresholds, _, threshold_feasible = _select_thresholds(
                validation_prediction,
                proposed.validation,
                settings,
                config,
            )
            raw_prediction, elapsed = timed_call(
                predict_rule_based_model,
                fitted_rules[model_name],
                test,
                config,
            )
            prediction = _calibrated_prediction(
                raw_prediction, thresholds, config
            )
            row = _metrics(
                test,
                prediction,
                elapsed,
                model_name,
                rule_training_time / len(fitted_rules),
            )
            row["dataset"] = dataset
            row["medium_threshold"] = thresholds["medium"]
            row["high_threshold"] = thresholds["high"]
            row["threshold_security_feasible"] = threshold_feasible
            rows.append(row)

        start = perf_counter()
        fitted_ml = fit_ml_baselines(train, config)
        ml_training_time = perf_counter() - start
        for model_name, model in fitted_ml.items():
            prediction, elapsed = timed_call(
                predict_ml_baseline, model, test
            )
            row = _metrics(
                test,
                prediction,
                elapsed,
                model_name,
                ml_training_time / len(fitted_ml),
            )
            row["dataset"] = dataset
            rows.append(row)

        selected_literature = [
            DRTBAC_NAME,
            SCRBAC_NAME,
            IFTAC_NAME,
        ]
        start = perf_counter()
        fitted_literature = fit_recent_dynamic_baselines(
            train,
            config,
            selected_methods=selected_literature,
        )
        literature_training_time = perf_counter() - start
        for model_name in selected_literature:
            model = fitted_literature[model_name]
            validation_prediction = predict_recent_dynamic_baseline(
                model,
                proposed.validation,
            )
            thresholds, _, threshold_feasible = _select_thresholds(
                validation_prediction,
                proposed.validation,
                settings,
                config,
            )
            raw_prediction, elapsed = timed_call(
                predict_recent_dynamic_baseline,
                model,
                test,
            )
            prediction = _calibrated_prediction(
                raw_prediction,
                thresholds,
                config,
            )
            row = _metrics(
                test,
                prediction,
                elapsed,
                model_name,
                literature_training_time / len(selected_literature),
            )
            row["dataset"] = dataset
            row["medium_threshold"] = thresholds["medium"]
            row["high_threshold"] = thresholds["high"]
            row["threshold_security_feasible"] = threshold_feasible
            rows.append(row)

        for source_name, target_name in [
            ("Proposed without fairness", "Proposed without fairness"),
            ("Proposed with fairness", "Proposed with fairness"),
        ]:
            row = proposed.metrics[
                proposed.metrics["model"].eq(source_name)
            ].iloc[0].to_dict()
            row["model"] = target_name
            row["dataset"] = dataset
            rows.append(row)
        print(f"Completed risk baseline comparison: {dataset}")

    metrics = pd.DataFrame(rows)
    ordered_models = [
        "Traditional RiskBAC",
        "Equal-weight TOPSIS",
        "T1FS-TOPSIS",
        "CRITIC-TOPSIS without time decay",
        "Logistic Regression",
        "Random Forest",
        DRTBAC_NAME,
        SCRBAC_NAME,
        IFTAC_NAME,
        "Proposed without fairness",
        "Proposed with fairness",
    ]
    metrics["model"] = pd.Categorical(
        metrics["model"], ordered_models, ordered=True
    )
    metrics = metrics.sort_values(["dataset", "model"])
    targeted_run = args.datasets is not None
    targeted_name = "_".join(
        dataset.lower().replace("-", "_") for dataset in datasets
    )
    metrics_file = (
        f"{targeted_name}_risk_baseline_main_metrics.csv"
        if targeted_run
        else settings["metrics_file"]
    )
    path = results_dir / metrics_file
    metrics.to_csv(path, index=False)
    print(f"Saved: {path}")
    print(
        metrics[
            [
                "dataset",
                "model",
                "accuracy",
                "f1_macro",
                "f1_weighted",
                "auc_high_risk_ovr",
                "false_positive_rate_high",
                "false_negative_rate_high",
            ]
        ].round(6).to_string(index=False)
    )


if __name__ == "__main__":
    main()
