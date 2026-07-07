"""Run only the recent in-processing fairness baselines and merge results."""

from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.revision.evaluation.fairness_baseline_comparison import (
    _binary_features,
    _evaluate,
    _prediction,
)
from experiments.revision.evaluation.risk_baseline_main_experiment import _splits
from src.baselines import (
    fit_ours_supervised_calibration,
    predict_ours_supervised_calibration,
)
from src.config import load_config, project_path
from src.preprocess import fit_preprocessor, transform_dataset
from src.recent_fairness_baselines import (
    FairAdaBoostClassifier,
    FairC45Classifier,
    RUGDMCClassifier,
    select_recent_fair_model,
)


RECENT_METHODS = [
    "FAB adapted (2024)",
    "Fair-C4.5 adapted (2024)",
    "RUG-DMC adapted (2025)",
]


def _sample_indices(labels, groups, maximum, seed):
    if len(labels) <= maximum:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    strata = groups.astype(str) + "|" + labels.astype(str)
    selected = []
    for stratum in strata.unique():
        indices = np.flatnonzero(strata.to_numpy() == stratum)
        quota = max(1, int(round(maximum * len(indices) / len(labels))))
        selected.extend(
            rng.choice(indices, min(quota, len(indices)), replace=False)
        )
    return np.sort(np.asarray(selected, dtype=int))


def _merge_csv(path, fresh, key_column):
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old[key_column].isin(RECENT_METHODS)]
        combined = pd.concat([old, fresh], ignore_index=True, sort=False)
    else:
        combined = fresh
    combined.to_csv(path, index=False)
    return combined


def main():
    config = load_config()
    config["random_seed"] = 42
    config["supervised_calibration"]["type"] = "hist_gradient_boosting"
    settings = config["fairness_baseline_comparison"]
    recent = settings["recent_methods"]
    risk_settings = config["risk_baseline_main_experiment"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    metric_path = results_dir / settings["metrics_file"]
    group_path = results_dir / settings["group_metrics_file"]
    selection_path = results_dir / settings["recent_selection_file"]
    all_metrics, all_groups, all_selections = [], [], []

    for dataset in settings["datasets"]:
        train_raw, validation_raw, test_raw = _splits(
            dataset, config, processed_dir, risk_settings
        )
        artifacts = fit_preprocessor(train_raw, config)
        train = transform_dataset(train_raw, artifacts)
        validation = transform_dataset(validation_raw, artifacts)
        test = transform_dataset(test_raw, artifacts)
        fitted = fit_ours_supervised_calibration(train, config)
        validation_base = predict_ours_supervised_calibration(
            fitted, validation, config
        )
        test_base = predict_ours_supervised_calibration(fitted, test, config)
        train_x = _binary_features(
            type("Result", (), {"fitted_model": fitted})(), train
        )
        validation_x = _binary_features(
            type("Result", (), {"fitted_model": fitted})(), validation
        )
        test_x = _binary_features(
            type("Result", (), {"fitted_model": fitted})(), test
        )
        train_y = train["true_risk_label"].eq("high").astype(int)
        validation_y = validation["true_risk_label"].eq("high").astype(int)

        specs = [
            (
                RECENT_METHODS[0],
                [
                    (
                        f"lambda={value}",
                        lambda value=value: FairAdaBoostClassifier(
                            n_estimators=int(recent["fab_estimators"]),
                            fairness_weight=float(value),
                            seed=config["random_seed"],
                        ),
                    )
                    for value in recent["fab_fairness_weights"]
                ],
                min(int(recent["fab_maximum_samples"]), 50000),
            ),
            (
                RECENT_METHODS[1],
                [
                    (
                        f"alpha={value}",
                        lambda value=value: FairC45Classifier(
                            max_depth=int(recent["fair_c45_max_depth"]),
                            min_samples_leaf=int(
                                recent["fair_c45_min_samples_leaf"]
                            ),
                            fairness_weight=float(value),
                            n_thresholds=8,
                        ),
                    )
                    for value in recent["fair_c45_weights"]
                ],
                10000,
            ),
            (
                RECENT_METHODS[2],
                [
                    (
                        f"epsilon={value}",
                        lambda value=value: RUGDMCClassifier(
                            max_rules=int(recent["rug_max_rules"]),
                            max_depth=int(recent["rug_max_depth"]),
                            penalty=float(recent["rug_penalty"]),
                            epsilon=float(value),
                            maximum_samples=int(recent["rug_maximum_samples"]),
                            seed=config["random_seed"],
                        ),
                    )
                    for value in recent["rug_epsilon_values"]
                ],
                20000,
            ),
        ]
        for method, constructors, maximum in specs:
            selected = _sample_indices(
                train_y,
                train["fairness_group"],
                maximum,
                config["random_seed"],
            )
            start = perf_counter()
            model, selected_name, records = select_recent_fair_model(
                constructors,
                train_x.iloc[selected].to_numpy(),
                train_y.iloc[selected],
                train["fairness_group"].iloc[selected],
                validation_x.to_numpy(),
                validation_y,
                validation["fairness_group"],
            )
            training_time = perf_counter() - start
            start = perf_counter()
            scores = pd.Series(
                model.predict_proba(test_x.to_numpy())[:, 1],
                index=test.index,
            )
            elapsed = perf_counter() - start
            prediction = _prediction(test_base, scores.ge(0.5), scores)
            metrics, groups = _evaluate(test, prediction, method, elapsed)
            metrics.update(
                {
                    "dataset": dataset,
                    "status": "completed",
                    "training_time_seconds": training_time,
                    "selected_candidate": selected_name,
                    "training_samples": len(selected),
                    "implementation": "paper-mechanism adapted reproduction",
                }
            )
            groups.insert(0, "dataset", dataset)
            all_metrics.append(metrics)
            all_groups.append(groups)
            for record in records:
                all_selections.append(
                    {
                        "dataset": dataset,
                        "model": method,
                        "selected": record["candidate"] == selected_name,
                        "training_samples": len(selected),
                        "training_time_seconds": training_time,
                        **record,
                    }
                )
            print(f"Completed recent fairness baseline: {dataset} / {method}")

        _merge_csv(metric_path, pd.DataFrame(all_metrics), "model")
        _merge_csv(
            group_path,
            pd.concat(all_groups, ignore_index=True),
            "method",
        )
        pd.DataFrame(all_selections).to_csv(selection_path, index=False)

    print(pd.DataFrame(all_metrics)[
        [
            "dataset",
            "model",
            "f1_macro",
            "false_negative_rate_high",
            "equalized_odds_difference",
            "selected_candidate",
        ]
    ].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
