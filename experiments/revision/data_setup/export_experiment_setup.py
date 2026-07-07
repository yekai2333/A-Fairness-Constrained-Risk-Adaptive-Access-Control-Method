import json
import platform
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.data_generator import INDICATOR_COLUMNS, USER_TYPE_PARAMETERS
from src.preprocess import preprocess_and_save


def _label_rows(split_name, dataset):
    counts = dataset["true_risk_label"].value_counts().reindex(
        ["low", "medium", "high"], fill_value=0
    )
    return [
        {
            "section": "label_distribution",
            "split": split_name,
            "metric": label,
            "value": int(count),
            "ratio": float(count / len(dataset)),
        }
        for label, count in counts.items()
    ]


def _indicator_rows(split_name, dataset):
    rows = []
    for column in INDICATOR_COLUMNS:
        rows.append(
            {
                "section": "indicator_statistics",
                "split": split_name,
                "metric": column,
                "value": float(dataset[column].mean()),
                "ratio": float(dataset[column].std()),
            }
        )
    return rows


def _size_rows(split_name, dataset):
    metrics = {
        "users": dataset["user_id"].nunique(),
        "sessions": dataset["session_id"].nunique(),
        "requests": dataset["request_id"].nunique(),
        "missing_values": int(dataset.isna().sum().sum()),
        "duplicate_request_ids": int(dataset["request_id"].duplicated().sum()),
    }
    return [
        {
            "section": "dataset_size",
            "split": split_name,
            "metric": metric,
            "value": int(value),
            "ratio": "",
        }
        for metric, value in metrics.items()
    ]


def main():
    config = load_config()
    settings = config["preprocessing"]
    generation = config["data_generation"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    source_path = processed_dir / generation["output_file"]
    source_dataset = pd.read_csv(source_path)
    train, test, artifacts, train_path, test_path, parameters_path = preprocess_and_save(config)

    dataset_statistics = []
    for split_name, dataset in [
        ("full", source_dataset),
        ("train", train),
        ("test", test),
    ]:
        dataset_statistics.extend(_size_rows(split_name, dataset))
        dataset_statistics.extend(_label_rows(split_name, dataset))
        dataset_statistics.extend(_indicator_rows(split_name, dataset))
    statistics_df = pd.DataFrame(dataset_statistics)
    statistics_path = results_dir / settings["dataset_statistics_file"]
    statistics_df.to_csv(statistics_path, index=False)

    setup = {
        "dataset": {
            "name": "Synthetic labeled risk-aware access request dataset",
            "source_file": str(source_path.relative_to(PROJECT_ROOT)),
            "train_file": str(train_path.relative_to(PROJECT_ROOT)),
            "test_file": str(test_path.relative_to(PROJECT_ROOT)),
            "number_of_users": int(source_dataset["user_id"].nunique()),
            "number_of_sessions": int(source_dataset["session_id"].nunique()),
            "number_of_access_requests": int(source_dataset["request_id"].nunique()),
            "seven_risk_indicators": INDICATOR_COLUMNS,
            "user_types": list(USER_TYPE_PARAMETERS),
            "generation_rules": {
                "users": generation["num_users"],
                "sessions_per_user": generation["sessions_per_user"],
                "requests_per_session": generation["requests_per_session"],
                "start_time": generation["start_time"],
                "session_interval_hours": generation["session_interval_hours"],
                "request_interval_minutes": generation["request_interval_minutes"],
                "user_type_probabilities": generation["user_type_probabilities"],
            },
        },
        "preprocessing": {
            "steps": [
                "validate required columns and unique request IDs",
                "split users into train and test groups with label stratification",
                "fit missing-value medians on training data only",
                "fit 5th and 95th percentile clipping bounds on training data only",
                "clip outliers before normalization",
                "apply min-max normalization using training clipping bounds",
                "invert benefit indicators so larger transformed values mean higher risk",
                "encode low, medium, and high labels as integers",
            ],
            "split_method": settings["split_method"],
            "train_ratio": settings["train_ratio"],
            "test_ratio": 1.0 - settings["train_ratio"],
            "missing_value_strategy": settings["missing_value_strategy"],
            "normalization_method": settings["normalization_method"],
            "outlier_clipping": {
                "lower_quantile": settings["outlier_lower_quantile"],
                "upper_quantile": settings["outlier_upper_quantile"],
            },
            "benefit_indicators": settings["benefit_indicators"],
            "cost_indicators": settings["cost_indicators"],
            "label_encoding": settings["label_encoding"],
            "parameters_file": str(parameters_path.relative_to(PROJECT_ROOT)),
        },
        "reproducibility": {
            "random_seed": config["random_seed"],
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "pyyaml": yaml.__version__,
            },
        },
    }

    setup_path = results_dir / settings["experiment_setup_file"]
    with setup_path.open("w", encoding="utf-8") as setup_file:
        json.dump(setup, setup_file, indent=2, ensure_ascii=False)

    train_users = set(train["user_id"])
    test_users = set(test["user_id"])
    overlap = train_users & test_users
    print(f"Saved experiment setup: {setup_path}")
    print(f"Saved dataset statistics: {statistics_path}")
    print(f"Saved preprocessing parameters: {parameters_path}")
    print(f"Train rows: {len(train)}, users: {len(train_users)}")
    print(f"Test rows: {len(test)}, users: {len(test_users)}")
    print(f"Train/test user overlap: {len(overlap)}")
    print("\nTrain label distribution:")
    print(train["true_risk_label"].value_counts(normalize=True).round(4).to_string())
    print("\nTest label distribution:")
    print(test["true_risk_label"].value_counts(normalize=True).round(4).to_string())
    print("\nTransformed indicator ranges:")
    print(train[INDICATOR_COLUMNS].agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main()
