import json
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.data_generator import INDICATOR_COLUMNS
from src.fuzzy_sets import build_it2fs_matrix, build_t1fs_matrix
from src.models import run_proposed_model, run_topsis_model


def _assert_unit_interval(name, values):
    minimum = float(values.min().min() if isinstance(values, pd.DataFrame) else values.min())
    maximum = float(values.max().max() if isinstance(values, pd.DataFrame) else values.max())
    if minimum < -1e-8 or maximum > 1.0 + 1e-8:
        raise AssertionError(f"{name} must stay in [0, 1], got [{minimum}, {maximum}]")
    return {"min": minimum, "max": maximum}


def main():
    config = load_config()
    settings = config["preprocessing"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(processed_dir / settings["train_file"])
    test = pd.read_csv(processed_dir / settings["test_file"])
    train_features = train[INDICATOR_COLUMNS]

    t1fs = build_t1fs_matrix(train_features, config)
    it2fs = build_it2fs_matrix(train_features, config)
    checks = {
        "t1fs": _assert_unit_interval("T1FS memberships", t1fs),
        "it2fs_lower": _assert_unit_interval("IT2FS lower memberships", it2fs.lower),
        "it2fs_upper": _assert_unit_interval("IT2FS upper memberships", it2fs.upper),
        "fou_width": _assert_unit_interval("IT2FS FOU width", it2fs.fou_width),
    }
    if (it2fs.lower > it2fs.upper).any().any():
        raise AssertionError("IT2FS lower memberships must not exceed upper memberships")

    variants = {
        "no_fuzzy": run_topsis_model(test, fuzzy_mode="none", config=config),
        "t1fs": run_topsis_model(test, fuzzy_mode="t1fs", config=config),
        "proposed_it2fs": run_proposed_model(test, config=config),
    }
    output_rows = []
    scored_test = test[
        ["request_id", "user_id", "true_risk_label", "true_risk_label_encoded"]
    ].copy()
    for name, result in variants.items():
        if abs(float(result.weights.sum()) - 1.0) > 1e-8:
            raise AssertionError(f"{name} CRITIC weights must sum to 1")
        score_range = _assert_unit_interval(f"{name} risk score", result.risk_score)
        checks[f"{name}_risk_score"] = score_range
        scored_test[f"{name}_risk_score"] = result.risk_score
        scored_test[f"{name}_risk_level"] = result.risk_level
        scored_test[f"{name}_access_decision"] = result.access_decision
        for indicator, weight in result.weights.items():
            output_rows.append(
                {"model": name, "indicator": indicator, "weight": float(weight)}
            )

    weights_path = results_dir / "core_model_weights.csv"
    scores_path = results_dir / "core_model_test_scores.csv"
    checks_path = results_dir / "core_model_validation.json"
    pd.DataFrame(output_rows).to_csv(weights_path, index=False)
    scored_test.to_csv(scores_path, index=False)
    with checks_path.open("w", encoding="utf-8") as checks_file:
        json.dump(checks, checks_file, indent=2)

    print("Core model validation passed.")
    print(f"Saved weights: {weights_path}")
    print(f"Saved test scores: {scores_path}")
    print(f"Saved validation checks: {checks_path}")
    print("\nProposed model CRITIC weights:")
    print(variants["proposed_it2fs"].weights.round(6).to_string())
    print("\nProposed risk score summary:")
    print(variants["proposed_it2fs"].risk_score.describe().round(6).to_string())
    print("\nProposed access decisions:")
    print(variants["proposed_it2fs"].access_decision.value_counts().to_string())
    print("\nMean FOU width by indicator:")
    print(it2fs.fou_width.mean().round(6).to_string())


if __name__ == "__main__":
    main()
