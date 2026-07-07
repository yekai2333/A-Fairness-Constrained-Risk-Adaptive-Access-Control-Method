import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.data_generator import INDICATOR_COLUMNS
from src.fuzzy_sets import (
    GAUSSIAN_INDICATORS,
    TRAPEZOIDAL_INDICATORS,
    TRIANGULAR_INDICATORS,
    build_it2fs_matrix,
    build_t1fs_matrix,
)
from src.plot_style import paper_subplots, save_figure, style_axis


SHAPES = {
    "Gaussian": sorted(GAUSSIAN_INDICATORS),
    "Triangular": sorted(TRIANGULAR_INDICATORS),
    "Trapezoidal": sorted(TRAPEZOIDAL_INDICATORS),
}


def _shape_for_indicator(indicator):
    for shape, indicators in SHAPES.items():
        if indicator in indicators:
            return shape
    raise ValueError(f"Unknown fuzzy shape for indicator: {indicator}")


def main():
    config = load_config()
    settings = config["fuzzy_membership_analysis"]
    results_dir = project_path(config["project"]["results_dir"])
    figures_dir = project_path(config["project"]["figures_dir"])
    values = np.linspace(0.0, 1.0, 201)
    grid = pd.DataFrame({indicator: values for indicator in INDICATOR_COLUMNS})
    t1 = build_t1fs_matrix(grid, config)
    it2 = build_it2fs_matrix(grid, config)

    representatives = [
        ("time_activity_deviation", "Gaussian"),
        ("risk_history_decay", "Triangular"),
        ("abnormal_request_ratio", "Trapezoidal"),
    ]
    fig, axes = paper_subplots(1, 3, figsize=(14, 4))
    for ax, (indicator, shape) in zip(axes, representatives):
        ax.fill_between(
            values,
            it2.lower[indicator],
            it2.upper[indicator],
            color="#56B4E9",
            alpha=0.35,
            label="IT2FS footprint of uncertainty",
        )
        ax.plot(values, t1[indicator], linestyle="--", color="#D55E00", label="T1FS")
        ax.plot(values, it2.lower[indicator], color="#0072B2", linewidth=1.3)
        ax.plot(values, it2.upper[indicator], color="#0072B2", linewidth=1.3)
        ax.set_xlabel("Normalized indicator value")
        ax.set_ylabel("Risk membership")
        ax.set_ylim(-0.02, 1.02)
        style_axis(ax)
    axes[0].legend(fontsize=8)
    save_figure(fig, figures_dir, settings["figure_name"])

    parameters = config["model"]["fuzzy_sets"]
    rows = []
    for indicator in INDICATOR_COLUMNS:
        shape = _shape_for_indicator(indicator)
        rows.append(
            {
                "indicator": indicator,
                "membership_shape": shape,
                "t1_parameters": json.dumps(parameters[shape.lower()]["t1"] if shape != "Gaussian" else {
                    "center": parameters["gaussian"]["center"],
                    "sigma": parameters["gaussian"]["t1_sigma"],
                }),
                "it2_lower_parameters": json.dumps(parameters[shape.lower()]["it2_lower"] if shape != "Gaussian" else {
                    "center": parameters["gaussian"]["center"],
                    "sigma": parameters["gaussian"]["it2_lower_sigma"],
                }),
                "it2_upper_parameters": json.dumps(parameters[shape.lower()]["it2_upper"] if shape != "Gaussian" else {
                    "center": parameters["gaussian"]["center"],
                    "sigma": parameters["gaussian"]["it2_upper_sigma"],
                }),
            }
        )
    parameter_path = results_dir / settings["parameter_file"]
    pd.DataFrame(rows).to_csv(parameter_path, index=False)
    print(f"Saved fuzzy membership parameters: {parameter_path}")
    print(f"Saved figures: {figures_dir / settings['figure_name']}.png and .pdf")


if __name__ == "__main__":
    main()
