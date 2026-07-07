"""Generate paper-ready main and baseline figures for the three datasets."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.plot_style import COLORS, apply_paper_style, save_figure, style_axis


RESULTS_DIR = PROJECT_ROOT / "results"
OUTPUT_DIR = PROJECT_ROOT / "figures" / "experiment_results"
DATASETS = ["CASAS", "UNSW-NB15", "LANL"]


SHORT_LABELS = {
    "Traditional RiskBAC": "RiskBAC",
    "Equal-weight TOPSIS": "EW-TOPSIS",
    "T1FS-TOPSIS": "T1FS-TOPSIS",
    "CRITIC-TOPSIS without time decay": "CRITIC-TOPSIS",
    "Logistic Regression": "Logistic",
    "Random Forest": "RF",
    "Proposed without fairness": "Proposed w/o fairness",
    "Proposed with fairness": "Proposed + fairness",
    "No fairness": "No fairness",
    "Reweighing": "Reweighing",
    "ThresholdOptimizer (EO)": "ThresholdOptimizer",
    "Reductions-based EO": "Reductions EO",
    "Reject Option (multi-group style)": "Reject Option",
    "Proposed randomized EO": "Proposed randomized EO",
    "DR-TBAC adapted (2025)": "DR-TBAC adapted",
    "SC-RBAC adapted (2023)": "SC-RBAC adapted",
    "IFT-AC adapted (2024)": "IFT-AC adapted",
    "FAB adapted (2024)": "FAB adapted",
    "Fair-C4.5 adapted (2024)": "Fair-C4.5 adapted",
    "RUG-DMC adapted (2025)": "RUG-DMC adapted",
}


def _load_with_overrides(base_file, overrides):
    base = pd.read_csv(RESULTS_DIR / base_file)
    frames = [base[~base["dataset"].isin(overrides)]]
    for dataset, filename in overrides.items():
        override = pd.read_csv(RESULTS_DIR / filename)
        frames.append(override[override["dataset"].eq(dataset)])
    return pd.concat(frames, ignore_index=True)


def _color(model, index):
    if "Proposed with fairness" in model or "randomized EO" in model:
        return "#D55E00"
    if "Proposed without fairness" in model or model == "No fairness":
        return "#0072B2"
    return COLORS[index % len(COLORS)]


def _annotate_horizontal(ax, bars, values):
    for bar, value in zip(bars, values):
        ax.text(
            min(float(value) + 0.012, 0.965),
            bar.get_y() + bar.get_height() / 2,
            f"{float(value):.3f}",
            va="center",
            fontsize=8,
        )


def _main_figure(frame, dataset):
    rows = frame[frame["dataset"].eq(dataset)].copy()
    rows["high_risk_recall"] = 1.0 - rows["false_negative_rate_high"]
    rows["fairness_score"] = 1.0 - rows["equalized_odds_difference"]
    metrics = [
        ("accuracy", "Accuracy"),
        ("f1_macro", "Macro-F1"),
        ("auc_high_risk_ovr", "High-risk AUC"),
        ("high_risk_recall", "High-risk recall"),
        ("fairness_score", "1 - EOD"),
    ]
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    x = np.arange(len(metrics))
    width = 0.36
    for index, (_, row) in enumerate(rows.iterrows()):
        values = [float(row[column]) for column, _ in metrics]
        bars = ax.bar(
            x + (index - 0.5) * width,
            values,
            width,
            label=SHORT_LABELS.get(row["model"], row["model"]),
            color=_color(row["model"], index),
        )
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score (higher is better)")
    ax.set_title(f"{dataset}: Main Experiment")
    ax.legend(loc="lower right")
    style_axis(ax)
    return fig


def _combined_main_figure(frame):
    """Combine the three dataset-level main experiments into one figure."""
    metrics = [
        ("accuracy", "Accuracy"),
        ("f1_macro", "Macro-F1"),
        ("auc_high_risk_ovr", "High-risk AUC"),
        ("high_risk_recall", "High-risk recall"),
        ("fairness_score", "1 - EOD"),
    ]
    apply_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8), sharey=True)
    x = np.arange(len(metrics))
    width = 0.36
    for axis, dataset in zip(axes, DATASETS):
        rows = frame[frame["dataset"].eq(dataset)].copy()
        rows["high_risk_recall"] = 1.0 - rows["false_negative_rate_high"]
        rows["fairness_score"] = 1.0 - rows["equalized_odds_difference"]
        for index, (_, row) in enumerate(rows.iterrows()):
            values = [float(row[column]) for column, _ in metrics]
            bars = axis.bar(
                x + (index - 0.5) * width,
                values,
                width,
                label=SHORT_LABELS.get(row["model"], row["model"]),
                color=_color(row["model"], index),
            )
            axis.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=2)
        axis.set_xticks(x)
        axis.set_xticklabels(
            ["Accuracy", "Macro-F1", "AUC", "Recall", "1-EOD"],
            rotation=20,
            ha="right",
        )
        axis.set_ylim(0.0, 1.08)
        axis.set_title(dataset)
        style_axis(axis)
    axes[0].set_ylabel("Score (higher is better)")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.015),
    )
    fig.suptitle("Main Experiment Across Three Datasets", fontsize=15, y=1.01)
    fig.subplots_adjust(bottom=0.23, top=0.86, wspace=0.16)
    return fig


def _three_panel_horizontal(frame, dataset, metrics, title):
    rows = frame[frame["dataset"].eq(dataset)].copy()
    labels = [SHORT_LABELS.get(model, model) for model in rows["model"]]
    y = np.arange(len(rows))
    apply_paper_style()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14.5, max(5.5, 0.58 * len(rows) + 1.8)),
        sharey=True,
    )
    colors = [_color(model, index) for index, model in enumerate(rows["model"])]
    for axis, (column, label, direction) in zip(axes, metrics):
        values = pd.to_numeric(rows[column], errors="coerce").fillna(0.0)
        bars = axis.barh(y, values, color=colors, height=0.68)
        axis.set_xlim(0.0, 1.03)
        axis.set_xlabel(f"{label}\n({direction})")
        _annotate_horizontal(axis, bars, values)
        style_axis(axis, grid_axis="x")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    fig.suptitle(f"{dataset}: {title}", fontsize=13, y=1.01)
    return fig


def _combined_baseline_figure(frame, metrics, title):
    """Combine three dataset baseline comparisons in a 3-by-3 panel."""
    model_order = list(dict.fromkeys(frame["model"].tolist()))
    labels = [SHORT_LABELS.get(model, model) for model in model_order]
    colors = [_color(model, index) for index, model in enumerate(model_order)]
    apply_paper_style()
    height = max(12.0, 0.43 * len(model_order) * len(DATASETS) + 2.5)
    fig, axes = plt.subplots(
        len(DATASETS),
        len(metrics),
        figsize=(18.0, height),
        sharex=True,
        sharey=True,
    )
    y = np.arange(len(model_order))
    for row_index, dataset in enumerate(DATASETS):
        rows = (
            frame[frame["dataset"].eq(dataset)]
            .set_index("model")
            .reindex(model_order)
        )
        for column_index, (column, label, direction) in enumerate(metrics):
            axis = axes[row_index, column_index]
            values = pd.to_numeric(rows[column], errors="coerce").fillna(0.0)
            bars = axis.barh(y, values, color=colors, height=0.68)
            axis.set_xlim(0.0, 1.03)
            axis.invert_yaxis()
            style_axis(axis, grid_axis="x")
            if row_index == 0:
                axis.set_title(f"{label}\n({direction})")
            if column_index == 0:
                axis.set_ylabel(dataset, fontweight="bold")
                axis.set_yticks(y)
                axis.set_yticklabels(labels)
            _annotate_horizontal(axis, bars, values)
    fig.suptitle(title, fontsize=15, y=0.995)
    fig.subplots_adjust(
        left=0.20,
        right=0.985,
        top=0.94,
        bottom=0.06,
        hspace=0.13,
        wspace=0.10,
    )
    return fig


def main():
    # The unified experiment files are now authoritative for all datasets.
    # Legacy per-dataset overrides may contain results from older pipelines.
    main_metrics = pd.read_csv(RESULTS_DIR / "fairness_main_metrics.csv")
    risk_metrics = pd.read_csv(RESULTS_DIR / "risk_baseline_main_metrics.csv")
    fairness_metrics = pd.read_csv(
        RESULTS_DIR / "fairness_baseline_metrics.csv"
    )

    generated = []
    combined_dir = OUTPUT_DIR
    combined_name = "combined_main_experiment"
    save_figure(
        _combined_main_figure(main_metrics),
        combined_dir,
        combined_name,
    )
    generated.extend(
        [
            combined_dir / f"{combined_name}.png",
            combined_dir / f"{combined_name}.pdf",
        ]
    )
    combined_risk_name = "combined_risk_baseline_comparison"
    save_figure(
        _combined_baseline_figure(
            risk_metrics,
            [
                ("f1_macro", "Macro-F1", "higher is better"),
                ("auc_high_risk_ovr", "High-risk AUC", "higher is better"),
                (
                    "false_negative_rate_high",
                    "High-risk FNR",
                    "lower is better",
                ),
            ],
            "Risk-identification Baselines Across Three Datasets",
        ),
        OUTPUT_DIR,
        combined_risk_name,
    )
    generated.extend(
        [
            OUTPUT_DIR / f"{combined_risk_name}.png",
            OUTPUT_DIR / f"{combined_risk_name}.pdf",
        ]
    )
    combined_fairness_name = "combined_fairness_baseline_comparison"
    save_figure(
        _combined_baseline_figure(
            fairness_metrics,
            [
                ("f1_macro", "Macro-F1", "higher is better"),
                (
                    "false_negative_rate_high",
                    "High-risk FNR",
                    "lower is better",
                ),
                (
                    "equalized_odds_difference",
                    "Equalized-odds difference",
                    "lower is better",
                ),
            ],
            "Fairness-algorithm Baselines Across Three Datasets",
        ),
        OUTPUT_DIR,
        combined_fairness_name,
    )
    generated.extend(
        [
            OUTPUT_DIR / f"{combined_fairness_name}.png",
            OUTPUT_DIR / f"{combined_fairness_name}.pdf",
        ]
    )
    for dataset in DATASETS:
        slug = dataset.lower().replace("-", "_")
        figure_dir = OUTPUT_DIR / slug

        name = f"{slug}_main_experiment"
        save_figure(_main_figure(main_metrics, dataset), figure_dir, name)
        generated.extend([figure_dir / f"{name}.png", figure_dir / f"{name}.pdf"])

        name = f"{slug}_risk_baseline_comparison"
        risk_figure = _three_panel_horizontal(
            risk_metrics,
            dataset,
            [
                ("f1_macro", "Macro-F1", "higher is better"),
                ("auc_high_risk_ovr", "High-risk AUC", "higher is better"),
                (
                    "false_negative_rate_high",
                    "High-risk FNR",
                    "lower is better",
                ),
            ],
            "Risk-identification Baselines",
        )
        save_figure(risk_figure, figure_dir, name)
        generated.extend([figure_dir / f"{name}.png", figure_dir / f"{name}.pdf"])

        name = f"{slug}_fairness_baseline_comparison"
        fairness_figure = _three_panel_horizontal(
            fairness_metrics,
            dataset,
            [
                ("f1_macro", "Macro-F1", "higher is better"),
                (
                    "false_negative_rate_high",
                    "High-risk FNR",
                    "lower is better",
                ),
                (
                    "equalized_odds_difference",
                    "Equalized-odds difference",
                    "lower is better",
                ),
            ],
            "Fairness-algorithm Baselines",
        )
        save_figure(fairness_figure, figure_dir, name)
        generated.extend([figure_dir / f"{name}.png", figure_dir / f"{name}.pdf"])

    for path in generated:
        print(path)
    print(f"Generated {len(generated)} files.")


if __name__ == "__main__":
    main()
