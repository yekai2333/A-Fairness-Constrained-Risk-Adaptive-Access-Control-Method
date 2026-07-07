from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_generator import INDICATOR_COLUMNS, save_labeled_dataset


def main():
    dataset, summary, dataset_path, summary_path = save_labeled_dataset()

    print(f"Saved labeled dataset: {dataset_path}")
    print(f"Saved distribution summary: {summary_path}")
    print(f"Rows: {len(dataset)}")
    print(f"Users: {dataset['user_id'].nunique()}")
    print(f"Sessions: {dataset['session_id'].nunique()}")
    print(f"Requests: {dataset['request_id'].nunique()}")
    print("\nDistribution:")
    print(summary.to_string(index=False))
    print("\nIndicator ranges:")
    print(dataset[INDICATOR_COLUMNS + ["true_risk_score"]].agg(["min", "max"]).to_string())
    print("\nMissing values:")
    print(dataset.isna().sum().to_string())


if __name__ == "__main__":
    main()
