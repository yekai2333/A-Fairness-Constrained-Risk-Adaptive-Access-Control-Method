from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.revision.evaluation.dynamic_permission_experiment import (
    _build_raw_trajectory,
    _dynamic_permission,
    _load_preprocessing_artifacts,
    _summarize,
)
from src.baselines import (
    fit_ours_model,
    fit_ours_supervised_calibration,
    predict_ours_supervised_calibration,
    predict_rule_based_model,
)
from src.config import load_config, project_path
from src.plot_style import display_label, model_color, paper_subplots, save_figure, style_axis
from src.preprocess import transform_dataset
from src.recent_dynamic_baselines import (
    fit_recent_dynamic_baselines,
    predict_recent_dynamic_baseline,
)


def _ours_prediction(model, model_input, config):
    thresholds = config["baseline_comparison"]["ours"]
    rows = []
    for step in range(len(model_input)):
        prediction = predict_rule_based_model(
            model,
            model_input.iloc[[step]],
            config,
            {"medium": thresholds["medium_threshold"], "high": thresholds["high_threshold"]},
        )
        rows.append(
            {
                "risk_score": float(prediction.risk_score.iloc[0]),
                "predicted_risk_level": prediction.risk_level.iloc[0],
            }
        )
    return pd.DataFrame(rows)


def _ours_sc_prediction(model, model_input, config):
    rows = []
    for step in range(len(model_input)):
        prediction = predict_ours_supervised_calibration(
            model,
            model_input.iloc[[step]],
            config,
        )
        rows.append(
            {
                "risk_score": float(prediction.risk_score.iloc[0]),
                "predicted_risk_level": prediction.risk_level.iloc[0],
            }
        )
    return pd.DataFrame(rows)


def _recent_prediction(model, model_input):
    prediction = predict_recent_dynamic_baseline(model, model_input)
    return pd.DataFrame(
        {
            "risk_score": prediction.risk_score.to_numpy(),
            "predicted_risk_level": prediction.risk_level.to_numpy(),
        }
    )


def _build_trajectory(raw_trajectory, prediction, model_name, settings):
    trajectory = raw_trajectory.copy()
    trajectory["model"] = model_name
    trajectory["risk_score"] = prediction["risk_score"]
    trajectory["predicted_risk_level"] = prediction["predicted_risk_level"]
    trajectory["dynamic_permission"] = trajectory["risk_score"].map(
        lambda score: _dynamic_permission(score, settings["permission_thresholds"])
    )
    return trajectory


def _plot_comparison(trajectory, settings, figures_dir, figure_name):
    permission_order = [
        "permit",
        "secondary_authentication",
        "restrict",
        "deny",
        "quarantine",
    ]
    permission_codes = {permission: index for index, permission in enumerate(permission_order)}
    attack_start = settings["normal_steps"]
    recovery_start = attack_start + settings["attack_steps"]

    fig, axes = paper_subplots(2, 1, figsize=(12, 8), sharex=True)
    for index, (model_name, rows) in enumerate(trajectory.groupby("model", sort=False)):
        color = model_color(model_name, index)
        axes[0].plot(
            rows["step"],
            rows["risk_score"],
            marker="o",
            markersize=2.5,
            linewidth=1.6,
            color=color,
            label=display_label(model_name),
        )
        axes[1].step(
            rows["step"],
            rows["dynamic_permission"].map(permission_codes),
            where="post",
            linewidth=1.7,
            color=color,
            label=display_label(model_name),
        )
    axes[0].set_ylabel("Risk score")
    axes[0].legend(ncol=2)
    style_axis(axes[0])
    axes[1].set_yticks(range(len(permission_order)))
    axes[1].set_yticklabels(permission_order)
    axes[1].set_xlabel("Time step (12-hour interval)")
    axes[1].set_ylabel("Permission action")
    style_axis(axes[1])
    for ax in axes:
        ax.axvspan(attack_start, recovery_start, color="red", alpha=0.10)
        ax.axvspan(recovery_start, trajectory["step"].max(), color="green", alpha=0.08)
    save_figure(fig, figures_dir, figure_name)


def main():
    config = load_config()
    dynamic_settings = config["dynamic_permission_experiment"]
    comparison_settings = config["recent_dynamic_comparison"]
    preprocessing = config["preprocessing"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    figures_dir = project_path(config["project"]["figures_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(processed_dir / preprocessing["train_file"])
    raw_trajectory = _build_raw_trajectory(
        dynamic_settings,
        config["model"]["time_decay_lambda"],
    )
    artifacts = _load_preprocessing_artifacts(results_dir, preprocessing)
    model_input = transform_dataset(raw_trajectory, artifacts)

    fitted_ours_without_sc = fit_ours_model(train, config)
    fitted_ours = fit_ours_supervised_calibration(train, config)
    trajectories = [
        _build_trajectory(
            raw_trajectory,
            _ours_prediction(fitted_ours_without_sc, model_input, config),
            "Ours w/o SC",
            dynamic_settings,
        ),
        _build_trajectory(
            raw_trajectory,
            _ours_sc_prediction(fitted_ours, model_input, config),
            "Ours",
            dynamic_settings,
        )
    ]
    for model_name, fitted_model in fit_recent_dynamic_baselines(train, config).items():
        trajectories.append(
            _build_trajectory(
                raw_trajectory,
                _recent_prediction(fitted_model, model_input),
                model_name,
                dynamic_settings,
            )
        )

    trajectory = pd.concat(trajectories, ignore_index=True)
    summaries = []
    for model_name, rows in trajectory.groupby("model", sort=False):
        summary = _summarize(rows.reset_index(drop=True), dynamic_settings)
        summary.insert(0, "model", model_name)
        summaries.append(summary)
    summary = pd.concat(summaries, ignore_index=True)

    trajectory_path = results_dir / comparison_settings["trajectory_file"]
    summary_path = results_dir / comparison_settings["summary_file"]
    trajectory.to_csv(trajectory_path, index=False)
    summary.to_csv(summary_path, index=False)
    _plot_comparison(
        trajectory,
        dynamic_settings,
        figures_dir,
        comparison_settings["figure_name"],
    )

    print(f"Saved recent dynamic baseline trajectory: {trajectory_path}")
    print(f"Saved recent dynamic baseline summary: {summary_path}")
    print(f"Saved figures: {figures_dir / comparison_settings['figure_name']}.png and .pdf")
    print("\nRecent dynamic baseline comparison:")
    print(summary.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
