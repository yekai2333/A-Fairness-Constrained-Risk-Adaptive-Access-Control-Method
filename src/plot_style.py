"""Shared plotting helpers for paper-ready experiment figures."""

from pathlib import Path

from cycler import cycler
import matplotlib.pyplot as plt
import numpy as np


DPI = 300
COLORS = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#999999",
    "#000000",
]
METRIC_COLORS = {
    "Accuracy": "#0072B2",
    "Macro F1": "#E69F00",
    "High-risk AUC": "#009E73",
    "High-risk FPR": "#D55E00",
    "High-risk FNR": "#CC79A7",
}
MODEL_COLORS = {
    "Traditional": "#999999",
    "Traditional RiskBAC": "#999999",
    "Equal-weight TOPSIS": "#0072B2",
    "T1FS + CRITIC + Time Decay + TOPSIS": "#56B4E9",
    "IT2FS + CRITIC + TOPSIS": "#009E73",
    "Ours (Raw CRITIC)": "#CC79A7",
    "Ours w/o SC": "#D55E00",
    "Ours": "#D55E00",
    "Ours w/o SC (UNSW Macro-F1 calibrated)": "#E69F00",
    "Ours w/o SC (UNSW security-first)": "#D55E00",
    "Ours w/o SC (LANL Macro-F1 calibrated)": "#E69F00",
    "Ours w/o SC (LANL security-first)": "#D55E00",
    "Ours w/o SC (Default thresholds)": "#CC79A7",
    "Ours w/o SC (Macro-F1 calibrated)": "#E69F00",
    "Ours w/o SC (Security-first FNR<=0.10)": "#009E73",
    "Ours w/o SC (Security-first FNR<=0.15)": "#0072B2",
    "Logistic Regression": "#009E73",
    "Random Forest": "#0072B2",
    "RBACE-IoT-style (2025)": "#E69F00",
    "SC-RBAC adapted (2023)": "#56B4E9",
    "DR-TBAC adapted (2025)": "#CC79A7",
    "IFT-AC adapted (2024)": "#44AA99",
    "Proposed full model": "#D55E00",
    "w/o calibration": "#D55E00",
    "Proposed risk-scoring module": "#D55E00",
    "Raw-CRITIC variant": "#CC79A7",
    "Risk-scoring module + Macro-F1 calibration": "#E69F00",
    "Risk-scoring module + security-oriented calibration": "#D55E00",
    "RBACE-IoT-style": "#E69F00",
    "SC-RBAC-style": "#56B4E9",
    "DR-TBAC-lite": "#CC79A7",
}

LABEL_MAP = {
    "Ours": "Proposed full model",
    "Ours w/o SC": "w/o calibration",
    "Ours (Raw CRITIC)": "Raw-CRITIC variant",
    "Ours w/o SC (UNSW Macro-F1 calibrated)": "Risk-scoring module + Macro-F1 calibration",
    "Ours w/o SC (UNSW security-first)": "Risk-scoring module + security-oriented calibration",
    "Ours w/o SC (LANL Macro-F1 calibrated)": "Risk-scoring module + Macro-F1 calibration",
    "Ours w/o SC (LANL security-first)": "Risk-scoring module + security-oriented calibration",
    "Ours w/o SC (Default thresholds)": "Default thresholds",
    "Ours w/o SC (Macro-F1 calibrated)": "Macro-F1 calibration",
    "Ours w/o SC (Security-first FNR<=0.10)": "Security-first FNR<=0.10",
    "Ours w/o SC (Security-first FNR<=0.15)": "Security-first FNR<=0.15",
    "RBACE-IoT-style (2025)": "RBACE-IoT-style",
    "SC-RBAC adapted (2023)": "SC-RBAC",
    "DR-TBAC adapted (2025)": "DR-TBAC",
    "IFT-AC adapted (2024)": "IFT-AC",
    "Without fuzzy sets": "w/o fuzzy modeling",
    "Replace IT2FS with T1FS": "T1FS variant",
    "Without CRITIC": "w/o CRITIC",
    "Without time decay": "w/o time decay",
    "Without CRITIC and time decay": "w/o CRITIC/time decay",
}


def display_label(label):
    return LABEL_MAP.get(label, label)


def display_labels(labels):
    return [display_label(label) for label in labels]


def apply_paper_style():
    """Apply a restrained, colorblind-friendly style for paper figures."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": cycler(color=COLORS),
            "legend.fontsize": 9,
            "savefig.bbox": "tight",
            "savefig.dpi": DPI,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def paper_subplots(*args, **kwargs):
    apply_paper_style()
    return plt.subplots(*args, **kwargs)


def style_axis(ax, grid_axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.6, alpha=0.35)


def save_figure(fig, figures_dir, figure_name):
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(figures_dir / f"{figure_name}.png", dpi=DPI, bbox_inches="tight")
    fig.savefig(figures_dir / f"{figure_name}.pdf", bbox_inches="tight")
    plt.close(fig)


def metric_color(metric_name, index=0):
    return METRIC_COLORS.get(metric_name, COLORS[index % len(COLORS)])


def model_color(model_name, index=0):
    return MODEL_COLORS.get(model_name) or MODEL_COLORS.get(
        display_label(model_name),
        COLORS[index % len(COLORS)],
    )


def grouped_metric_bars(
    metrics_df,
    category_column,
    metrics,
    labels,
    xlabel,
    title=None,
    figsize=(13, 6),
    rotation=25,
):
    """Create a consistently styled grouped metric comparison chart."""
    fig, ax = paper_subplots(figsize=figsize)
    positions = np.arange(len(metrics_df))
    width = 0.8 / len(metrics)
    for index, (metric, label) in enumerate(zip(metrics, labels)):
        offset = (index - (len(metrics) - 1) / 2) * width
        ax.bar(
            positions + offset,
            metrics_df[metric],
            width=width,
            label=label,
            color=metric_color(label, index),
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(
        display_labels(metrics_df[category_column]),
        rotation=rotation,
        ha="right",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    style_axis(ax)
    return fig, ax
