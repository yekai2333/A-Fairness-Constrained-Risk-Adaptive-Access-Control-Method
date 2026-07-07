"""Plot validation-only beta-rho and gamma parameter selection."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.plot_style import apply_paper_style, save_figure, style_axis


RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures" / "experiment_results"
DATASETS = ["CASAS", "UNSW-NB15", "LANL"]


def _effective_gamma_eligible(frame):
    strict = frame["eligible"].fillna(False).astype(bool)
    adaptive = (
        frame["adaptive_eligible"].fillna(False).astype(bool)
        if "adaptive_eligible" in frame
        else False
    )
    return strict | adaptive


def main():
    beta_rho = pd.read_csv(
        RESULTS_DIR / "fairness_main_beta_rho_validation.csv"
    )
    gamma = pd.read_csv(
        RESULTS_DIR / "fairness_main_gamma_validation.csv"
    )
    selected = pd.read_csv(
        RESULTS_DIR / "fairness_main_selected_parameters.csv"
    ).set_index("dataset")

    apply_paper_style()
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(14.5, 13.0),
        gridspec_kw={"width_ratios": [1.0, 1.65]},
    )
    for row, dataset in enumerate(DATASETS):
        heat_axis = axes[row, 0]
        curve_axis = axes[row, 1]
        beta_rows = beta_rho[beta_rho["dataset"].eq(dataset)].copy()
        betas = np.sort(beta_rows["beta"].unique())
        rhos = np.sort(beta_rows["fnr_limit"].unique())
        matrix = (
            beta_rows.pivot(
                index="fnr_limit",
                columns="beta",
                values="fairness_loss",
            )
            .reindex(index=rhos, columns=betas)
            .to_numpy()
        )
        image = heat_axis.imshow(
            matrix,
            cmap="YlGnBu_r",
            aspect="auto",
            origin="lower",
        )
        heat_axis.set_xticks(np.arange(len(betas)))
        heat_axis.set_xticklabels([f"{value:.2f}" for value in betas])
        heat_axis.set_yticks(np.arange(len(rhos)))
        heat_axis.set_yticklabels([f"{value:.2f}" for value in rhos])
        heat_axis.set_xlabel(r"Fairness weight $\beta$")
        heat_axis.set_ylabel(
            f"{dataset}\nFNR limit " + r"$\rho$",
            fontweight="bold",
        )
        if row == 0:
            heat_axis.set_title(
                r"$\beta$-$\rho$ validation: fairness loss",
                pad=14,
            )
        for y_index, rho in enumerate(rhos):
            for x_index, beta in enumerate(betas):
                item = beta_rows[
                    np.isclose(beta_rows["beta"], beta)
                    & np.isclose(beta_rows["fnr_limit"], rho)
                ].iloc[0]
                text_color = (
                    "white"
                    if matrix[y_index, x_index]
                    < np.nanmedian(matrix)
                    else "#202124"
                )
                heat_axis.text(
                    x_index,
                    y_index,
                    f"{matrix[y_index, x_index]:.3f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=text_color,
                )
                if not bool(item["eligible"]):
                    heat_axis.text(
                        x_index + 0.33,
                        y_index + 0.30,
                        "×",
                        ha="center",
                        va="center",
                        fontsize=10,
                        color="#B22222",
                        fontweight="bold",
                    )
        selected_beta = float(selected.loc[dataset, "selected_beta"])
        selected_rho = float(selected.loc[dataset, "selected_fnr_limit"])
        selected_x = int(np.flatnonzero(np.isclose(betas, selected_beta))[0])
        selected_y = int(np.flatnonzero(np.isclose(rhos, selected_rho))[0])
        heat_axis.scatter(
            selected_x,
            selected_y,
            marker="*",
            s=240,
            facecolor="#FF2D00",
            edgecolor="white",
            linewidth=1.1,
            zorder=5,
            label="Selected",
        )
        heat_axis.legend(loc="upper right", fontsize=8)
        colorbar = fig.colorbar(image, ax=heat_axis, fraction=0.046, pad=0.04)
        colorbar.ax.tick_params(labelsize=8)

        gamma_rows = gamma[gamma["dataset"].eq(dataset)].copy()
        gamma_rows["high_risk_recall"] = (
            1.0 - gamma_rows["high_risk_fnr"]
        )
        gamma_rows["fairness_score"] = (
            1.0 - gamma_rows["fairness_loss"] / 2.0
        )
        curve_axis.plot(
            gamma_rows["gamma"],
            gamma_rows["macro_f1"],
            label="Macro-F1",
            linewidth=1.8,
        )
        curve_axis.plot(
            gamma_rows["gamma"],
            gamma_rows["high_risk_recall"],
            label="High-risk recall",
            linewidth=1.8,
        )
        curve_axis.plot(
            gamma_rows["gamma"],
            gamma_rows["fairness_score"],
            label="1 - fairness loss / 2",
            linewidth=1.8,
        )
        curve_axis.plot(
            gamma_rows["gamma"],
            gamma_rows["selection_utility"],
            label="Selection utility",
            linewidth=1.8,
            linestyle="--",
            color="#7A3E9D",
        )
        eligible = _effective_gamma_eligible(gamma_rows)
        curve_axis.scatter(
            gamma_rows.loc[eligible, "gamma"],
            gamma_rows.loc[eligible, "selection_utility"],
            s=13,
            color="#5A5A5A",
            alpha=0.50,
            label="Feasible candidates" if row == 0 else None,
            zorder=3,
        )
        selected_row = gamma_rows[gamma_rows["selected"]].iloc[0]
        selected_gamma = float(selected_row["gamma"])
        curve_axis.axvline(
            selected_gamma,
            color="#D55E00",
            linewidth=2.0,
            linestyle=":",
        )
        curve_axis.scatter(
            [selected_gamma],
            [float(selected_row["selection_utility"])],
            marker="*",
            s=180,
            color="#D55E00",
            edgecolor="white",
            linewidth=0.9,
            zorder=5,
        )
        curve_axis.annotate(
            rf"$\gamma^*={selected_gamma:.2f}$",
            xy=(selected_gamma, float(selected_row["selection_utility"])),
            xytext=(8, 12),
            textcoords="offset points",
            fontsize=9,
            color="#A33A00",
            fontweight="bold",
        )
        curve_axis.set_xlim(0.0, 1.0)
        curve_axis.set_ylim(0.0, 1.02)
        curve_axis.set_xlabel(r"Randomized mixing strength $\gamma$")
        curve_axis.set_ylabel("Validation score")
        style_axis(curve_axis)
        if row == 0:
            curve_axis.set_title(
                r"$\gamma$ validation under safety and utility constraints",
                pad=14,
            )
            curve_axis.legend(
                loc="lower left",
                ncol=2,
                fontsize=8,
            )

    fig.suptitle(
        r"Validation-only Selection of $\beta$, $\rho$, and $\gamma$",
        fontsize=16,
        y=0.995,
    )
    fig.subplots_adjust(
        left=0.09,
        right=0.97,
        top=0.94,
        bottom=0.06,
        hspace=0.34,
        wspace=0.25,
    )
    save_figure(
        fig,
        FIGURES_DIR,
        "fairness_parameter_validation",
    )
    print(FIGURES_DIR / "fairness_parameter_validation.png")
    print(FIGURES_DIR / "fairness_parameter_validation.pdf")


if __name__ == "__main__":
    main()
