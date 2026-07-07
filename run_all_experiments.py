import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"

SCRIPTS = {
    "generate": "experiments/revision/data_setup/generate_labeled_dataset.py",
    "inspect": "experiments/revision/data_setup/inspect_labeled_dataset.py",
    "preprocess": "experiments/revision/data_setup/export_experiment_setup.py",
    "validate": "experiments/revision/evaluation/validate_core_models.py",
    "baseline": "experiments/revision/evaluation/baseline_comparison.py",
    "fairness": "experiments/revision/evaluation/fairness_experiment.py",
    "fairness-stability": "experiments/revision/evaluation/fairness_multi_seed_stability.py",
    "fairness-main": "experiments/revision/evaluation/fairness_main_experiment.py",
    "nonlinear-main": "experiments/revision/evaluation/nonlinear_main_experiment.py",
    "risk-baseline-main": "experiments/revision/evaluation/risk_baseline_main_experiment.py",
    "fairness-baselines": "experiments/revision/evaluation/fairness_baseline_comparison.py",
    "casas": "experiments/revision/evaluation/casas_experiment.py",
    "joint-calibration": "experiments/revision/diagnostics/joint_parameter_calibration.py",
    "ablation": "experiments/revision/evaluation/ablation_study.py",
    "lambda": "experiments/revision/evaluation/lambda_sensitivity.py",
    "scalability": "experiments/revision/evaluation/scalability_experiment.py",
    "dynamic": "experiments/revision/evaluation/dynamic_permission_experiment.py",
    "dynamic-baselines": "experiments/revision/evaluation/recent_dynamic_baseline_comparison.py",
    "stability": "experiments/revision/evaluation/multi_seed_stability.py",
    "classification-diagnostics": "experiments/revision/diagnostics/classification_diagnostics.py",
    "fuzzy-membership": "experiments/revision/diagnostics/fuzzy_membership_analysis.py",
    "significance": "experiments/revision/diagnostics/statistical_significance_analysis.py",
    "critic-strategy": "experiments/revision/diagnostics/critic_strategy_diagnostics.py",
    "critic-sensitivity": "experiments/revision/diagnostics/critic_parameter_sensitivity.py",
    "explainability": "experiments/revision/diagnostics/explainability_analysis.py",
    "threshold": "experiments/revision/diagnostics/threshold_calibration.py",
    "security-threshold": "experiments/revision/diagnostics/security_threshold_calibration.py",
    "semi-real": "experiments/revision/evaluation/semi_real_experiment.py",
    "unsw": "experiments/revision/evaluation/unsw_nb15_experiment.py",
    "lanl": "experiments/revision/evaluation/lanl_auth_experiment.py",
}

DATA_SETUP = ["generate", "inspect", "preprocess"]
QUICK = DATA_SETUP + ["validate", "baseline", "fairness", "ablation", "lambda"]
PAPER = DATA_SETUP + [
    "validate",
    "joint-calibration",
    "baseline",
    "fairness",
    "classification-diagnostics",
    "fuzzy-membership",
    "ablation",
    "lambda",
    "scalability",
    "dynamic-baselines",
    "stability",
    "significance",
    "explainability",
]
DIAGNOSTICS = [
    "critic-strategy",
    "critic-sensitivity",
    "threshold",
    "security-threshold",
    "fairness-stability",
]
FULL = PAPER + DIAGNOSTICS
PROFILES = {
    "quick": QUICK,
    "paper": PAPER,
    "diagnostics": DIAGNOSTICS,
    "full": FULL,
    "unsw": ["unsw"],
    "lanl": ["lanl"],
    "casas": ["casas"],
    "fairness-main": ["fairness-main"],
    "nonlinear-main": ["nonlinear-main"],
    "risk-baseline-main": ["risk-baseline-main"],
    "fairness-baselines": ["fairness-baselines"],
    "all": PAPER + ["unsw", "lanl"],
    "archive": FULL + ["dynamic", "semi-real", "unsw", "lanl"],
    "fairness-stability": ["fairness-stability"],
}

PROFILE_REQUIRED_FILES = {
    "semi-real": ["data/cybersecurity_attacks.csv"],
    "unsw": [
        "data/UNSW_NB15_CSV/UNSW_NB15_training-set.csv",
        "data/UNSW_NB15_CSV/UNSW_NB15_testing-set.csv",
    ],
    "casas": [
        "data/CASAS Smart Home/labeled/hh101.csv",
        "data/CASAS Smart Home/labeled/tm001.csv",
        "data/CASAS Smart Home/labeled/rw101.csv",
        "data/CASAS Smart Home/labeled/mva001.csv",
    ],
    "lanl": [
        "data/LANL/auth_sample_2gb.txt",
        "data/LANL/redteam.txt",
    ],
}


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run reproducible revised risk-aware access-control experiments."
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        default="quick",
        help="Experiment bundle to run. Default: quick.",
    )
    parser.add_argument(
        "--only",
        choices=sorted(SCRIPTS),
        help="Run one named experiment instead of a profile.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the selected commands without executing them.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue after a failed script and report all failures.",
    )
    return parser.parse_args()


def _selected_steps(args):
    return [args.only] if args.only else PROFILES[args.profile]


def _check_required_files(steps):
    missing = []
    for step in steps:
        for relative_path in PROFILE_REQUIRED_FILES.get(step, []):
            if not (PROJECT_ROOT / relative_path).is_file():
                missing.append(relative_path)
    if missing:
        formatted = "\n".join(f"  - {path}" for path in sorted(set(missing)))
        raise FileNotFoundError(f"Missing required source files:\n{formatted}")


def _command(step):
    return [sys.executable, str(PROJECT_ROOT / SCRIPTS[step])]


def _write_report(report):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = RESULTS_DIR / "reproduction_run_report.json"
    with report_path.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, ensure_ascii=False, indent=2)
    return report_path


def main():
    args = _parse_args()
    steps = _selected_steps(args)
    _check_required_files(steps)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Python: {sys.executable}")
    print(f"Selected steps ({len(steps)}): {', '.join(steps)}")

    if args.dry_run:
        for index, step in enumerate(steps, start=1):
            print(f"[{index}/{len(steps)}] {' '.join(_command(step))}")
        return 0

    report = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "profile": args.profile,
        "only": args.only,
        "python_executable": sys.executable,
        "python_version": sys.version,
        "project_root": str(PROJECT_ROOT),
        "steps": [],
    }
    failed_steps = []
    total_start = perf_counter()

    for index, step in enumerate(steps, start=1):
        command = _command(step)
        print(f"\n[{index}/{len(steps)}] Running {step}: {SCRIPTS[step]}", flush=True)
        start = perf_counter()
        completed = subprocess.run(command, cwd=str(PROJECT_ROOT), check=False)
        duration = perf_counter() - start
        status = "completed" if completed.returncode == 0 else "failed"
        report["steps"].append(
            {
                "name": step,
                "script": SCRIPTS[step],
                "status": status,
                "return_code": completed.returncode,
                "duration_seconds": round(duration, 6),
            }
        )
        print(f"[{status}] {step} in {duration:.2f} seconds", flush=True)
        if completed.returncode != 0:
            failed_steps.append(step)
            if not args.continue_on_error:
                break

    report["finished_at"] = datetime.now().isoformat(timespec="seconds")
    report["duration_seconds"] = round(perf_counter() - total_start, 6)
    report["status"] = "failed" if failed_steps else "completed"
    report["failed_steps"] = failed_steps
    report_path = _write_report(report)
    print(f"\nRun report: {report_path}")
    print(f"Overall status: {report['status']}")
    return 1 if failed_steps else 0


if __name__ == "__main__":
    raise SystemExit(main())
