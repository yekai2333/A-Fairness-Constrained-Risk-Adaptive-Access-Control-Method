import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import fit_ours_model, predict_rule_based_model
from src.config import load_config, project_path
from src.preprocess import PreprocessingArtifacts, transform_dataset
from src.plot_style import model_color, paper_subplots, save_figure, style_axis


def _interpolate(start, end, progress):
    return start + (end - start) * progress


def _phase_profile(phase, progress):
    normal = {
        "time_activity_deviation": 0.12,
        "geo_mobility_anomaly": 0.08,
        "api_call_compliance": 0.95,
        "abnormal_request_ratio": 0.05,
        "network_fluctuation_entropy": 0.12,
    }
    attack = {
        "time_activity_deviation": 0.95,
        "geo_mobility_anomaly": 0.92,
        "api_call_compliance": 0.08,
        "abnormal_request_ratio": 0.96,
        "network_fluctuation_entropy": 0.94,
    }
    if phase == "normal":
        return normal
    if phase == "attack":
        return {
            indicator: _interpolate(normal[indicator], attack[indicator], progress)
            for indicator in normal
        }
    return {
        indicator: _interpolate(attack[indicator], normal[indicator], progress)
        for indicator in normal
    }


def _instantaneous_history_target(phase, progress):
    if phase == "normal":
        return 0.10
    if phase == "attack":
        return _interpolate(0.45, 0.98, progress)
    return 0.10


def _build_raw_trajectory(settings, decay_lambda):
    phase_steps = [
        ("normal", settings["normal_steps"]),
        ("attack", settings["attack_steps"]),
        ("recovery", settings["recovery_steps"]),
    ]
    timestamp = pd.Timestamp("2025-02-01T08:00:00")
    interval_hours = settings["interval_hours"]
    interval_days = interval_hours / 24.0
    history_decay_factor = np.exp(-decay_lambda * interval_days)
    history_risk = 0.10
    rows = []
    step = 0

    for phase, count in phase_steps:
        for phase_step in range(count):
            progress = phase_step / max(count - 1, 1)
            profile = _phase_profile(phase, progress)
            target = _instantaneous_history_target(phase, progress)
            history_risk = max(target, history_risk * history_decay_factor)
            rows.append(
                {
                    "user_id": "dynamic_user_001",
                    "session_id": "dynamic_session_001",
                    "request_id": f"dynamic_request_{step:03d}",
                    "timestamp": timestamp.isoformat(),
                    "user_type": "dynamic_case",
                    "role_privilege_level": 2,
                    "risk_history_decay": history_risk,
                    **profile,
                    "true_risk_score": target,
                    "true_risk_label": "high" if phase == "attack" else "low",
                    "phase": phase,
                    "phase_step": phase_step,
                    "step": step,
                    "history_decay_factor": history_decay_factor,
                }
            )
            timestamp += pd.Timedelta(hours=interval_hours)
            step += 1
    return pd.DataFrame(rows)


def _load_preprocessing_artifacts(results_dir, preprocessing):
    path = results_dir / preprocessing["preprocessing_parameters_file"]
    with path.open("r", encoding="utf-8") as parameters_file:
        parameters = json.load(parameters_file)
    return PreprocessingArtifacts(
        medians=parameters["medians"],
        lower_bounds=parameters["lower_bounds"],
        upper_bounds=parameters["upper_bounds"],
        label_encoding=parameters["label_encoding"],
        benefit_indicators=tuple(parameters["benefit_indicators"]),
        cost_indicators=tuple(parameters["cost_indicators"]),
    )


def _dynamic_permission(risk_score, thresholds):
    if risk_score >= thresholds["quarantine"]:
        return "quarantine"
    if risk_score >= thresholds["deny"]:
        return "deny"
    if risk_score >= thresholds["restrict"]:
        return "restrict"
    if risk_score >= thresholds["secondary_authentication"]:
        return "secondary_authentication"
    return "permit"


def _first_step_where(trajectory, mask):
    matches = trajectory.loc[mask, "step"]
    return int(matches.iloc[0]) if not matches.empty else None


def _stable_recovery_step(trajectory, recovery_start, stable_steps):
    actions = trajectory["dynamic_permission"].tolist()
    for step in range(recovery_start, len(actions) - stable_steps + 1):
        if all(action == "permit" for action in actions[step : step + stable_steps]):
            return step
    return None


def _summarize(trajectory, settings):
    attack_start = settings["normal_steps"]
    recovery_start = attack_start + settings["attack_steps"]
    restrictive = trajectory["dynamic_permission"].ne("permit")
    containment = trajectory["dynamic_permission"].isin(["deny", "quarantine"])
    first_restriction = _first_step_where(trajectory, restrictive & (trajectory["step"] >= attack_start))
    first_containment = _first_step_where(trajectory, containment & (trajectory["step"] >= attack_start))
    recovery_step = _stable_recovery_step(
        trajectory,
        recovery_start,
        settings["stable_recovery_steps"],
    )
    normal_rows = trajectory[trajectory["phase"].eq("normal")]
    permission_switches = int(
        trajectory["dynamic_permission"].ne(trajectory["dynamic_permission"].shift()).sum() - 1
    )
    state_switches = int(
        trajectory["predicted_risk_level"].ne(trajectory["predicted_risk_level"].shift()).sum() - 1
    )
    adjustment_latency = None if first_restriction is None else first_restriction - attack_start
    exposure_window = None if first_containment is None else first_containment - attack_start
    recovery_time = None if recovery_step is None else recovery_step - recovery_start
    false_restriction_rate = float(normal_rows["dynamic_permission"].ne("permit").mean())
    false_denial_rate = float(
        normal_rows["dynamic_permission"].isin(["deny", "quarantine"]).mean()
    )
    attack_steps = settings["attack_steps"]
    recovery_steps = settings["recovery_steps"]
    latency_penalty = 1.0 if adjustment_latency is None else adjustment_latency / attack_steps
    containment_penalty = 1.0 if exposure_window is None else exposure_window / attack_steps
    recovery_penalty = 1.0 if recovery_time is None else recovery_time / recovery_steps
    adaptability_score = 1.0 - np.mean(
        [
            latency_penalty,
            containment_penalty,
            recovery_penalty,
            false_restriction_rate,
            false_denial_rate,
        ]
    )
    return pd.DataFrame(
        [
            {
                "permission_adjustment_latency_steps": adjustment_latency,
                "permission_adjustment_latency_hours": None
                if adjustment_latency is None
                else adjustment_latency * settings["interval_hours"],
                "exposure_window_steps": exposure_window,
                "exposure_window_hours": None
                if exposure_window is None
                else exposure_window * settings["interval_hours"],
                "containment_success": first_containment is not None,
                "state_switch_count": state_switches,
                "permission_switch_count": permission_switches,
                "recovery_time_steps": recovery_time,
                "recovery_time_hours": None
                if recovery_time is None
                else recovery_time * settings["interval_hours"],
                "false_restriction_rate": false_restriction_rate,
                "false_denial_rate": false_denial_rate,
                "adaptability_score": float(adaptability_score),
                "attack_start_step": attack_start,
                "recovery_start_step": recovery_start,
                "stable_recovery_steps": settings["stable_recovery_steps"],
            }
        ]
    )


def _plot_trajectory(trajectory, settings, figures_dir, figure_name):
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
    axes[0].plot(
        trajectory["step"],
        trajectory["risk_score"],
        marker="o",
        markersize=3,
        color=model_color("Ours w/o SC"),
    )
    for label, threshold in settings["permission_thresholds"].items():
        axes[0].axhline(threshold, linestyle="--", linewidth=1.0, label=label)
    axes[0].set_ylabel("Risk score")
    axes[0].legend(ncol=2)
    style_axis(axes[0])

    axes[1].step(
        trajectory["step"],
        trajectory["dynamic_permission"].map(permission_codes),
        where="post",
        linewidth=2.0,
        color="#009E73",
    )
    axes[1].set_yticks(range(len(permission_order)))
    axes[1].set_yticklabels(permission_order)
    axes[1].set_xlabel("Time step (12-hour interval)")
    axes[1].set_ylabel("Permission action")
    style_axis(axes[1])

    for ax in axes:
        ax.axvspan(attack_start, recovery_start, color="red", alpha=0.10, label="attack phase")
        ax.axvspan(recovery_start, len(trajectory) - 1, color="green", alpha=0.08)
    save_figure(fig, figures_dir, figure_name)


def main():
    config = load_config()
    settings = config["dynamic_permission_experiment"]
    preprocessing = config["preprocessing"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    figures_dir = project_path(config["project"]["figures_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(processed_dir / preprocessing["train_file"])
    fitted_ours = fit_ours_model(train, config)
    raw_trajectory = _build_raw_trajectory(settings, config["model"]["time_decay_lambda"])
    artifacts = _load_preprocessing_artifacts(results_dir, preprocessing)
    model_input = transform_dataset(raw_trajectory, artifacts)
    thresholds = config["baseline_comparison"]["ours"]
    online_predictions = []
    for step in range(len(model_input)):
        prediction = predict_rule_based_model(
            fitted_ours,
            model_input.iloc[[step]],
            config,
            {"medium": thresholds["medium_threshold"], "high": thresholds["high_threshold"]},
        )
        online_predictions.append(
            {
                "risk_score": float(prediction.risk_score.iloc[0]),
                "predicted_risk_level": prediction.risk_level.iloc[0],
                "base_access_decision": prediction.access_decision.iloc[0],
            }
        )
    online_predictions = pd.DataFrame(online_predictions)

    trajectory = raw_trajectory.copy()
    trajectory["risk_score"] = online_predictions["risk_score"]
    trajectory["predicted_risk_level"] = online_predictions["predicted_risk_level"]
    trajectory["base_access_decision"] = online_predictions["base_access_decision"]
    trajectory["dynamic_permission"] = trajectory["risk_score"].map(
        lambda score: _dynamic_permission(score, settings["permission_thresholds"])
    )
    summary = _summarize(trajectory, settings)

    trajectory_path = results_dir / settings["trajectory_file"]
    summary_path = results_dir / settings["summary_file"]
    trajectory.to_csv(trajectory_path, index=False)
    summary.to_csv(summary_path, index=False)
    _plot_trajectory(trajectory, settings, figures_dir, settings["figure_name"])

    print(f"Saved dynamic trajectory: {trajectory_path}")
    print(f"Saved dynamic summary: {summary_path}")
    print(f"Saved figures: {figures_dir / settings['figure_name']}.png and .pdf")
    print("\nDynamic permission summary:")
    print(summary.to_string(index=False))
    print("\nPermission transitions:")
    changes = trajectory[
        trajectory["dynamic_permission"].ne(trajectory["dynamic_permission"].shift())
    ]
    print(changes[["step", "phase", "risk_score", "predicted_risk_level", "dynamic_permission"]].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
