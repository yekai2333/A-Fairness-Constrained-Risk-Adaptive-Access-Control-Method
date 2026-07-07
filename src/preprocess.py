import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import load_config, project_path
from src.data_generator import INDICATOR_COLUMNS


IDENTIFIER_COLUMNS = ["user_id", "session_id", "request_id", "timestamp", "user_type"]
TARGET_COLUMNS = ["true_risk_score", "true_risk_label"]


@dataclass(frozen=True)
class PreprocessingArtifacts:
    medians: dict
    lower_bounds: dict
    upper_bounds: dict
    label_encoding: dict
    benefit_indicators: tuple
    cost_indicators: tuple

    def to_dict(self):
        return {
            "medians": self.medians,
            "lower_bounds": self.lower_bounds,
            "upper_bounds": self.upper_bounds,
            "label_encoding": self.label_encoding,
            "benefit_indicators": list(self.benefit_indicators),
            "cost_indicators": list(self.cost_indicators),
        }


def validate_dataset(df):
    required_columns = set(IDENTIFIER_COLUMNS + INDICATOR_COLUMNS + TARGET_COLUMNS)
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    if df["request_id"].duplicated().any():
        raise ValueError("request_id must be unique")


def _dominant_user_labels(df):
    label_order = {"low": 0, "medium": 1, "high": 2}

    def select_label(labels):
        counts = labels.value_counts()
        maximum_count = counts.max()
        candidates = counts[counts == maximum_count].index
        return max(candidates, key=label_order.get)

    return df.groupby("user_id")["true_risk_label"].agg(select_label)


def stratified_group_split(df, train_ratio, random_seed):
    rng = np.random.default_rng(random_seed)
    user_labels = _dominant_user_labels(df)
    train_users = []
    test_users = []

    for label in ["low", "medium", "high"]:
        users = user_labels[user_labels == label].index.to_numpy(copy=True)
        rng.shuffle(users)
        split_index = int(round(len(users) * train_ratio))
        if len(users) > 1:
            split_index = min(max(split_index, 1), len(users) - 1)
        train_users.extend(users[:split_index])
        test_users.extend(users[split_index:])

    train_df = df[df["user_id"].isin(train_users)].copy()
    test_df = df[df["user_id"].isin(test_users)].copy()
    return train_df, test_df


def fit_preprocessor(train_df, config=None):
    config = config or load_config()
    settings = config["preprocessing"]
    validate_dataset(train_df)

    medians = {}
    lower_bounds = {}
    upper_bounds = {}
    for column in INDICATOR_COLUMNS:
        values = pd.to_numeric(train_df[column], errors="coerce")
        medians[column] = float(values.median())
        filled_values = values.fillna(medians[column])
        lower_bounds[column] = float(filled_values.quantile(settings["outlier_lower_quantile"]))
        upper_bounds[column] = float(filled_values.quantile(settings["outlier_upper_quantile"]))

    return PreprocessingArtifacts(
        medians=medians,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        label_encoding=settings["label_encoding"],
        benefit_indicators=tuple(settings["benefit_indicators"]),
        cost_indicators=tuple(settings["cost_indicators"]),
    )


def transform_dataset(df, artifacts):
    validate_dataset(df)
    transformed = df.copy()

    for column in INDICATOR_COLUMNS:
        values = pd.to_numeric(transformed[column], errors="coerce")
        values = values.fillna(artifacts.medians[column])
        lower = artifacts.lower_bounds[column]
        upper = artifacts.upper_bounds[column]
        values = values.clip(lower=lower, upper=upper)
        normalized = (values - lower) / (upper - lower + 1e-8)

        # All transformed features use one direction: larger means riskier.
        if column in artifacts.benefit_indicators:
            normalized = 1.0 - normalized
        transformed[column] = normalized.clip(0.0, 1.0)

    transformed["true_risk_label_encoded"] = transformed["true_risk_label"].map(
        artifacts.label_encoding
    )
    if transformed["true_risk_label_encoded"].isna().any():
        raise ValueError("Unknown true_risk_label detected")
    transformed["true_risk_label_encoded"] = transformed["true_risk_label_encoded"].astype(int)
    return transformed


def preprocess_and_save(config=None):
    config = config or load_config()
    generation = config["data_generation"]
    settings = config["preprocessing"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    source_path = processed_dir / generation["output_file"]
    dataset = pd.read_csv(source_path)
    validate_dataset(dataset)
    train_df, test_df = stratified_group_split(
        dataset,
        train_ratio=settings["train_ratio"],
        random_seed=config["random_seed"],
    )
    artifacts = fit_preprocessor(train_df, config)
    train_processed = transform_dataset(train_df, artifacts)
    test_processed = transform_dataset(test_df, artifacts)

    train_path = processed_dir / settings["train_file"]
    test_path = processed_dir / settings["test_file"]
    parameters_path = results_dir / settings["preprocessing_parameters_file"]
    train_processed.to_csv(train_path, index=False)
    test_processed.to_csv(test_path, index=False)
    with parameters_path.open("w", encoding="utf-8") as parameters_file:
        json.dump(artifacts.to_dict(), parameters_file, indent=2, ensure_ascii=False)

    return train_processed, test_processed, artifacts, train_path, test_path, parameters_path

