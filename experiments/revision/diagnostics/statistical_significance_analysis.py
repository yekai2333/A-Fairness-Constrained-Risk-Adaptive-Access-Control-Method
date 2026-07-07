from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t, wilcoxon


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path


METRICS = [
    "accuracy",
    "f1_macro",
    "auc_high_risk_ovr",
    "false_positive_rate_high",
    "false_negative_rate_high",
]


def _confidence_intervals(per_seed, confidence_level):
    rows = []
    for model_name, group in per_seed.groupby("model", sort=False):
        for metric in METRICS:
            values = group[metric].dropna().to_numpy(dtype=float)
            standard_error = values.std(ddof=1) / np.sqrt(len(values))
            critical_value = t.ppf((1.0 + confidence_level) / 2.0, len(values) - 1)
            margin = critical_value * standard_error
            rows.append(
                {
                    "model": model_name,
                    "metric": metric,
                    "sample_count": len(values),
                    "mean": values.mean(),
                    "standard_deviation": values.std(ddof=1),
                    "confidence_level": confidence_level,
                    "ci_lower": values.mean() - margin,
                    "ci_upper": values.mean() + margin,
                }
            )
    return pd.DataFrame(rows)


def _paired_significance(per_seed):
    ours = per_seed[per_seed["model"] == "Ours"].set_index("seed")
    rows = []
    for model_name in per_seed["model"].drop_duplicates():
        if model_name == "Ours":
            continue
        other = per_seed[per_seed["model"] == model_name].set_index("seed")
        common_seeds = ours.index.intersection(other.index)
        for metric in METRICS:
            ours_values = ours.loc[common_seeds, metric].to_numpy(dtype=float)
            other_values = other.loc[common_seeds, metric].to_numpy(dtype=float)
            differences = ours_values - other_values
            if np.allclose(differences, 0.0):
                statistic, p_value = 0.0, 1.0
            else:
                statistic, p_value = wilcoxon(
                    ours_values,
                    other_values,
                    alternative="two-sided",
                )
            rows.append(
                {
                    "reference_model": "Ours",
                    "comparison_model": model_name,
                    "metric": metric,
                    "paired_seed_count": len(common_seeds),
                    "ours_mean": ours_values.mean(),
                    "comparison_mean": other_values.mean(),
                    "mean_difference_ours_minus_comparison": differences.mean(),
                    "wilcoxon_statistic": statistic,
                    "p_value_two_sided": p_value,
                }
            )
    return pd.DataFrame(rows)


def main():
    config = load_config()
    settings = config["statistical_significance"]
    results_dir = project_path(config["project"]["results_dir"])
    stability_file = results_dir / config["stability_experiment"]["per_seed_file"]
    per_seed = pd.read_csv(stability_file)
    intervals = _confidence_intervals(per_seed, settings["confidence_level"])
    significance = _paired_significance(per_seed)

    intervals_path = results_dir / settings["confidence_interval_file"]
    pairwise_path = results_dir / settings["pairwise_file"]
    intervals.to_csv(intervals_path, index=False)
    significance.to_csv(pairwise_path, index=False)
    print(f"Saved confidence intervals: {intervals_path}")
    print(f"Saved paired significance tests: {pairwise_path}")
    print("\nOurs paired Macro F1 comparisons:")
    print(
        significance[significance["metric"] == "f1_macro"][
            [
                "comparison_model",
                "mean_difference_ours_minus_comparison",
                "p_value_two_sided",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
