import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import fit_ml_baselines, fit_ours_model, predict_rule_based_model
from src.config import load_config, project_path
from src.data_generator import INDICATOR_COLUMNS
from src.explainability import (
    calculate_it2fs_attribute_contributions,
    summarize_attribute_importance,
)
from src.plot_style import display_label, model_color, paper_subplots, save_figure, style_axis


def _build_case_outputs(test, prediction, contributions, settings):
    selected = (
        pd.DataFrame(
            {
                "risk_score": prediction.risk_score,
                "predicted_risk_level": prediction.risk_level,
                "access_decision": prediction.access_decision,
            }
        )
        .loc[prediction.risk_level.eq("high")]
        .sort_values("risk_score", ascending=False)
        .head(settings["high_risk_case_count"])
    )
    case_rows = []
    contribution_rows = []
    for index, prediction_row in selected.iterrows():
        ranked = contributions["risk_evidence_share"].loc[index].sort_values(ascending=False)
        top_attributes = ranked.head(settings["top_attributes_per_case"]).index.tolist()
        case_rows.append(
            {
                "request_id": test.loc[index, "request_id"],
                "user_id": test.loc[index, "user_id"],
                "timestamp": test.loc[index, "timestamp"],
                "true_risk_label": test.loc[index, "true_risk_label"],
                "risk_score": float(prediction_row["risk_score"]),
                "predicted_risk_level": prediction_row["predicted_risk_level"],
                "access_decision": prediction_row["access_decision"],
                "top_contributing_attributes": json.dumps(top_attributes),
            }
        )
        for rank, indicator in enumerate(top_attributes, start=1):
            contribution_rows.append(
                {
                    "request_id": test.loc[index, "request_id"],
                    "user_id": test.loc[index, "user_id"],
                    "risk_score": float(prediction_row["risk_score"]),
                    "rank": rank,
                    "indicator": indicator,
                    "normalized_indicator_value": float(test.loc[index, indicator]),
                    "time_decayed_indicator_value": float(
                        contributions["decayed_features"].loc[index, indicator]
                    ),
                    "critic_weight": float(contributions["weights"][indicator]),
                    "it2fs_lower_membership": float(
                        contributions["membership_lower"].loc[index, indicator]
                    ),
                    "it2fs_upper_membership": float(
                        contributions["membership_upper"].loc[index, indicator]
                    ),
                    "fou_width": float(contributions["fou_width"].loc[index, indicator]),
                    "risk_evidence_share": float(
                        contributions["risk_evidence_share"].loc[index, indicator]
                    ),
                    "distance_from_low_risk_ideal_sq": float(
                        contributions["distance_from_worst_sq"].loc[index, indicator]
                    ),
                    "distance_from_high_risk_ideal_sq": float(
                        contributions["distance_from_best_sq"].loc[index, indicator]
                    ),
                    "contribution_direction": "increases_risk",
                }
            )
    return pd.DataFrame(case_rows), pd.DataFrame(contribution_rows)


def _calculate_ml_importance(train, test, config, settings):
    rows = []
    for model_name, model in fit_ml_baselines(train, config).items():
        result = permutation_importance(
            model,
            test[INDICATOR_COLUMNS],
            test["true_risk_label"],
            scoring="f1_macro",
            n_repeats=settings["permutation_repeats"],
            random_state=config["random_seed"],
            n_jobs=-1,
        )
        for indicator, mean, std in zip(
            INDICATOR_COLUMNS,
            result.importances_mean,
            result.importances_std,
        ):
            rows.append(
                {
                    "model": model_name,
                    "indicator": indicator,
                    "permutation_importance_f1_macro_mean": float(mean),
                    "permutation_importance_f1_macro_std": float(std),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["model", "permutation_importance_f1_macro_mean"],
        ascending=[True, False],
    )


def _plot_importance(attribute_importance, ml_importance, figures_dir, figure_name):
    ordered = attribute_importance.sort_values("mean_risk_evidence_share_high")
    fig, axes = paper_subplots(1, 2, figsize=(14, 6))
    axes[0].barh(
        ordered["indicator"],
        ordered["mean_risk_evidence_share_high"],
        color=model_color("Ours w/o SC"),
        label="Mean risk-evidence share",
    )
    axes[0].scatter(
        ordered["critic_weight"],
        ordered["indicator"],
        color="black",
        marker="x",
        label="CRITIC weight",
    )
    axes[0].set_xlabel("Relative contribution")
    axes[0].set_ylabel("Risk indicator")
    axes[0].legend()
    style_axis(axes[0], grid_axis="x")

    x_positions = np.arange(len(INDICATOR_COLUMNS))
    width = 0.36
    for offset, (model_name, rows) in enumerate(ml_importance.groupby("model", sort=False)):
        aligned = rows.set_index("indicator").reindex(INDICATOR_COLUMNS)
        axes[1].bar(
            x_positions + (offset - 0.5) * width,
            aligned["permutation_importance_f1_macro_mean"],
            width=width,
            yerr=aligned["permutation_importance_f1_macro_std"],
            capsize=3,
            color=model_color(model_name, offset),
            label=display_label(model_name),
        )
    axes[1].set_xticks(x_positions)
    axes[1].set_xticklabels(INDICATOR_COLUMNS, rotation=35, ha="right")
    axes[1].set_ylabel("Macro-F1 decrease after permutation")
    axes[1].legend()
    style_axis(axes[1])
    save_figure(fig, figures_dir, figure_name)


def main():
    config = load_config()
    preprocessing = config["preprocessing"]
    settings = config["explainability_experiment"]
    comparison = config["baseline_comparison"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    figures_dir = project_path(config["project"]["figures_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(processed_dir / preprocessing["train_file"])
    test = pd.read_csv(processed_dir / preprocessing["test_file"])
    fitted_ours = fit_ours_model(train, config)
    thresholds = {
        "medium": comparison["ours"]["medium_threshold"],
        "high": comparison["ours"]["high_threshold"],
    }
    prediction = predict_rule_based_model(fitted_ours, test, config, thresholds)
    contributions = calculate_it2fs_attribute_contributions(test, fitted_ours, config)
    attribute_importance = summarize_attribute_importance(
        contributions,
        prediction.risk_level.eq("high"),
    )
    high_risk_cases, case_contributions = _build_case_outputs(
        test,
        prediction,
        contributions,
        settings,
    )
    ml_importance = _calculate_ml_importance(train, test, config, settings)

    importance_path = results_dir / settings["attribute_importance_file"]
    cases_path = results_dir / settings["high_risk_cases_file"]
    contributions_path = results_dir / settings["case_contributions_file"]
    ml_path = results_dir / settings["ml_importance_file"]
    attribute_importance.to_csv(importance_path, index=False)
    high_risk_cases.to_csv(cases_path, index=False)
    case_contributions.to_csv(contributions_path, index=False)
    ml_importance.to_csv(ml_path, index=False)
    _plot_importance(attribute_importance, ml_importance, figures_dir, settings["figure_name"])

    print(f"Saved attribute importance: {importance_path}")
    print(f"Saved high-risk case explanations: {cases_path}")
    print(f"Saved case attribute contributions: {contributions_path}")
    print(f"Saved ML permutation importance: {ml_path}")
    print(f"Saved figures: {figures_dir / settings['figure_name']}.png and .pdf")
    print("\nOurs risk-scoring module attribute importance:")
    print(attribute_importance.round(6).to_string(index=False))
    print("\nHigh-risk case examples:")
    print(high_risk_cases.head(5).round(6).to_string(index=False))


if __name__ == "__main__":
    main()
