from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.data_generator import INDICATOR_COLUMNS


def main():
    config = load_config()
    generation = config["data_generation"]
    dataset_path = (
        project_path(config["project"]["processed_data_dir"]) / generation["output_file"]
    )
    results_dir = project_path(config["project"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    dataset = pd.read_csv(dataset_path)
    crosstab = pd.crosstab(dataset["user_type"], dataset["true_risk_label"]).reindex(
        columns=["low", "medium", "high"], fill_value=0
    )
    indicator_profile = (
        dataset.groupby("user_type")[INDICATOR_COLUMNS + ["true_risk_score"]]
        .mean()
        .round(6)
    )

    crosstab_path = results_dir / generation["crosstab_file"]
    indicator_profile_path = results_dir / generation["indicator_profile_file"]
    crosstab.to_csv(crosstab_path)
    indicator_profile.to_csv(indicator_profile_path)

    print(f"Dataset: {dataset_path}")
    print(f"Rows: {len(dataset)}")
    print(f"Users: {dataset['user_id'].nunique()}")
    print(f"Sessions: {dataset['session_id'].nunique()}")
    print(f"Duplicate request IDs: {dataset['request_id'].duplicated().sum()}")
    print(f"Missing values: {dataset.isna().sum().sum()}")
    print("\nLabel counts by user type:")
    print(crosstab.to_string())
    print("\nMean indicators by user type:")
    print(indicator_profile.to_string())
    print(f"\nSaved crosstab: {crosstab_path}")
    print(f"Saved indicator profile: {indicator_profile_path}")


if __name__ == "__main__":
    main()
