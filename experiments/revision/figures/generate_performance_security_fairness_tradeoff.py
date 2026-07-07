"""Generate the performance-security-fairness trade-off scatter plot."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.plot_style import apply_paper_style, style_axis


RESULTS_FILE = PROJECT_ROOT / "results" / "fairness_main_metrics.csv"
OUTPUT_DIR = PROJECT_ROOT / "figures" / "experiment_results"
OUTPUT_NAME = "performance_security_fairness_tradeoff"

DATASETS = ["CASAS", "UNSW-NB15", "LANL"]
MARKERS = {"CASAS": "o", "UNSW-NB15": "s", "LANL": "^"}
COLORS = {
    "Proposed without fairness": "#4C78A8",
    "Proposed with fairness": "#E45756",
}
LABELS = {
    "Proposed without fairness": "Before fairness",
    "Proposed with fairness": "After fairness",
}


def main():
    frame = pd.read_csv(RESULTS_FILE)
    frame["security_score"] = 1.0 - frame["false_negative_rate_high"]
    frame["fairness_score"] = 1.0 - frame["equalized_odds_difference"]

    apply_paper_style()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12.0, 4.6),
        layout="constrained",
    )
    norm = plt.Normalize(0.60, 1.00)
    cmap = plt.get_cmap("viridis")

    for ax, dataset in zip(axes, DATASETS):
        rows = frame[frame["dataset"].eq(dataset)].copy()
        before = rows[rows["model"].eq("Proposed without fairness")].iloc[0]
        after = rows[rows["model"].eq("Proposed with fairness")].iloc[0]

        ax.annotate(
            "",
            xy=(after["f1_macro"], after["security_score"]),
            xytext=(before["f1_macro"], before["security_score"]),
            arrowprops=dict(
                arrowstyle="->",
                color="#555555",
                lw=1.6,
                shrinkA=8,
                shrinkB=8,
            ),
            zorder=1,
        )

        for _, row in rows.iterrows():
            model = row["model"]
            ax.scatter(
                row["f1_macro"],
                row["security_score"],
                s=135,
                marker=MARKERS[dataset],
                c=[row["fairness_score"]],
                cmap=cmap,
                norm=norm,
                edgecolor=COLORS[model],
                linewidth=2.2,
                zorder=3,
            )
            offsets = {
                ("CASAS", "Proposed without fairness"): (6, 8),
                ("CASAS", "Proposed with fairness"): (6, -15),
                ("UNSW-NB15", "Proposed without fairness"): (6, 8),
                ("UNSW-NB15", "Proposed with fairness"): (6, -15),
                ("LANL", "Proposed without fairness"): (-82, 8),
                ("LANL", "Proposed with fairness"): (6, -15),
            }
            ax.annotate(
                LABELS[model],
                (row["f1_macro"], row["security_score"]),
                xytext=offsets[(dataset, model)],
                textcoords="offset points",
                fontsize=8,
            )

        x_values = rows["f1_macro"].to_numpy()
        y_values = rows["security_score"].to_numpy()
        x_margin = max(0.012, float(np.ptp(x_values)) * 0.75)
        y_margin = max(0.025, float(np.ptp(y_values)) * 0.55)
        ax.set_xlim(max(0.0, x_values.min() - x_margin), min(1.0, x_values.max() + x_margin))
        ax.set_ylim(max(0.0, y_values.min() - y_margin), min(1.0, y_values.max() + y_margin))
        ax.set_title(dataset)
        ax.set_xlabel("Performance: Macro-F1")
        if ax is axes[0]:
            ax.set_ylabel("Security: high-risk recall (1 - FNR)")
        style_axis(ax)

    scalar = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    colorbar = fig.colorbar(
        scalar,
        ax=axes,
        orientation="horizontal",
        fraction=0.08,
        pad=0.16,
        aspect=55,
    )
    colorbar.set_label("Fairness: 1 - EOD (higher is better)")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / f"{OUTPUT_NAME}.png", dpi=330, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{OUTPUT_NAME}.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
