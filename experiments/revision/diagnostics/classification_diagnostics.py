from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.metrics import LABELS
from src.plot_style import display_label, model_color, paper_subplots, save_figure, style_axis


def _plot_roc(roc_rows, figures_dir, figure_name):
    fig, ax = paper_subplots(figsize=(8, 6))
    for index, (model_name, rows) in enumerate(roc_rows.groupby("model", sort=False)):
        auc_value = rows["auc_high_risk_ovr"].iloc[0]
        ax.plot(
            rows["false_positive_rate"],
            rows["true_positive_rate"],
            linewidth=1.8,
            color=model_color(model_name, index),
            label=f"{display_label(model_name)} (AUC={auc_value:.3f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0, color="#666666")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(fontsize=8)
    style_axis(ax, grid_axis="both")
    save_figure(fig, figures_dir, figure_name)


def _plot_confusion(matrix, figures_dir, figure_name):
    normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = paper_subplots(figsize=(6, 5))
    image = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    for row in range(len(LABELS)):
        for column in range(len(LABELS)):
            ax.text(
                column,
                row,
                f"{matrix[row, column]}\n({normalized[row, column]:.1%})",
                ha="center",
                va="center",
                color="white" if normalized[row, column] > 0.55 else "black",
            )
    ax.set_xticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS)
    ax.set_yticks(range(len(LABELS)))
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted risk level")
    ax.set_ylabel("True risk level")
    fig.colorbar(image, ax=ax, label="Row-normalized ratio")
    save_figure(fig, figures_dir, figure_name)


def main():
    config = load_config()
    settings = config["classification_diagnostics"]
    results_dir = project_path(config["project"]["results_dir"])
    figures_dir = project_path(config["project"]["figures_dir"])
    predictions_file = results_dir / config["baseline_comparison"]["predictions_file"]
    predictions = pd.read_csv(predictions_file)
    high_risk_true = predictions["true_risk_label"].eq("high").to_numpy()

    roc_rows = []
    for model_name in settings["models"]:
        score_column = f"{model_name}_risk_score"
        if score_column not in predictions:
            raise KeyError(f"Missing baseline score column: {score_column}")
        false_positive_rate, true_positive_rate, thresholds = roc_curve(
            high_risk_true,
            predictions[score_column],
        )
        auc_value = float(np.trapz(true_positive_rate, false_positive_rate))
        roc_rows.extend(
            {
                "model": model_name,
                "false_positive_rate": fpr,
                "true_positive_rate": tpr,
                "threshold": threshold,
                "auc_high_risk_ovr": auc_value,
            }
            for fpr, tpr, threshold in zip(
                false_positive_rate,
                true_positive_rate,
                thresholds,
            )
        )

    roc_frame = pd.DataFrame(roc_rows)
    matrix = confusion_matrix(
        predictions["true_risk_label"],
        predictions["Ours_risk_level"],
        labels=LABELS,
    )
    confusion_rows = []
    for row, true_label in enumerate(LABELS):
        for column, predicted_label in enumerate(LABELS):
            confusion_rows.append(
                {
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    "count": int(matrix[row, column]),
                    "row_ratio": matrix[row, column] / max(matrix[row].sum(), 1),
                }
            )
    confusion_frame = pd.DataFrame(confusion_rows)

    roc_path = results_dir / settings["roc_file"]
    confusion_path = results_dir / settings["confusion_matrix_file"]
    roc_frame.to_csv(roc_path, index=False)
    confusion_frame.to_csv(confusion_path, index=False)
    _plot_roc(roc_frame, figures_dir, settings["roc_figure_name"])
    _plot_confusion(matrix, figures_dir, settings["confusion_matrix_figure_name"])
    print(f"Saved ROC data: {roc_path}")
    print(f"Saved Ours confusion matrix: {confusion_path}")
    print(
        roc_frame.groupby("model", sort=False)["auc_high_risk_ovr"]
        .first()
        .round(6)
        .to_string()
    )


if __name__ == "__main__":
    main()
