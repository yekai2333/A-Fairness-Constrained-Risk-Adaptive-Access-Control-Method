from copy import deepcopy
from pathlib import Path
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.models import classify_risk_scores, fit_topsis_model, predict_topsis_model


def _high_risk_fnr(labels, predictions):
    high_mask = labels.eq("high")
    return float(predictions.loc[high_mask].ne("high").mean())


def main():
    config = load_config()
    preprocessing = config["preprocessing"]
    settings = config["joint_parameter_calibration"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(processed_dir / preprocessing["train_file"])
    rows = []

    for max_weight in settings["constrained_max_weights"]:
        for critic_ratio in settings["blended_critic_ratios"]:
            for decay_lambda in settings["lambdas"]:
                run_config = deepcopy(config)
                run_config["critic_diagnostics"]["constrained_max_weight"] = float(max_weight)
                run_config["critic_diagnostics"]["blended_critic_ratio"] = float(critic_ratio)
                run_config["model"]["time_decay_lambda"] = float(decay_lambda)
                model = fit_topsis_model(
                    train,
                    fuzzy_mode="it2fs",
                    use_critic=True,
                    use_time_decay=True,
                    weight_strategy="constrained_blended",
                    config=run_config,
                )
                scores = predict_topsis_model(train, model, run_config).risk_score
                for medium_threshold in settings["medium_thresholds"]:
                    for high_threshold in settings["high_thresholds"]:
                        if medium_threshold >= high_threshold:
                            continue
                        thresholds = {
                            "medium": float(medium_threshold),
                            "high": float(high_threshold),
                        }
                        predictions = classify_risk_scores(
                            scores,
                            config=run_config,
                            thresholds=thresholds,
                        )
                        rows.append(
                            {
                                "constrained_max_weight": float(max_weight),
                                "blended_critic_ratio": float(critic_ratio),
                                "lambda": float(decay_lambda),
                                "medium_threshold": float(medium_threshold),
                                "high_threshold": float(high_threshold),
                                "train_accuracy": accuracy_score(
                                    train["true_risk_label"],
                                    predictions,
                                ),
                                "train_f1_macro": f1_score(
                                    train["true_risk_label"],
                                    predictions,
                                    average="macro",
                                    zero_division=0,
                                ),
                                "train_high_risk_fnr": _high_risk_fnr(
                                    train["true_risk_label"],
                                    predictions,
                                ),
                            }
                        )

    search = pd.DataFrame(rows)
    eligible = search[search["train_high_risk_fnr"] <= settings["fnr_limit"] + 1e-12]
    if eligible.empty:
        raise ValueError("No joint parameter candidate satisfies the configured FNR limit")
    selected = eligible.sort_values(
        ["train_f1_macro", "train_accuracy", "train_high_risk_fnr"],
        ascending=[False, False, True],
    ).head(1)
    search_path = results_dir / settings["search_file"]
    selected_path = results_dir / settings["selected_file"]
    search.to_csv(search_path, index=False)
    selected.to_csv(selected_path, index=False)

    print(f"Saved joint parameter search: {search_path}")
    print(f"Saved selected training-only configuration: {selected_path}")
    print("\nSelected training-only security-first configuration:")
    print(selected.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
