from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


LATEX_DIR = (
    PROJECT_ROOT
    / "A_Risk_Aware_Access_Control_Model_Based_on_Multi_Attribute_Behavior_Modeling_and_Fuzzy_Inference(1)"
)


COLORS = {
    "dark": "#46586f",
    "mid": "#aebdce",
    "light": "#f7f9fc",
    "accent": "#8ea9d8",
    "line": "#2f3f52",
}


def add_box(ax, x, y, w, h, title, lines, header=True, face=None, fs=8.5):
    face = face or COLORS["light"]
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.4,
        edgecolor=COLORS["line"],
        facecolor=face,
    )
    ax.add_patch(box)
    if header:
        header_h = min(0.052, h * 0.32)
        header_patch = Rectangle(
            (x, y + h - header_h),
            w,
            header_h,
            linewidth=0,
            facecolor=COLORS["mid"],
        )
        ax.add_patch(header_patch)
        ax.text(
            x + w / 2,
            y + h - header_h / 2,
            title,
            ha="center",
            va="center",
            fontsize=fs + 1.2,
            fontweight="bold",
        )
        text_y = y + h - header_h - 0.018
    else:
        ax.text(x + w / 2, y + h - 0.025, title, ha="center", va="top", fontsize=fs + 1, fontweight="bold")
        text_y = y + h - 0.065

    line_gap = min(0.027, (h - 0.07) / max(len(lines), 1))
    for i, line in enumerate(lines):
        ax.text(
            x + 0.025,
            text_y - i * line_gap,
            f"- {line}",
            ha="left",
            va="top",
            fontsize=fs,
        )


def arrow(ax, start, end, connectionstyle="arc3", ms=16):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=ms,
            linewidth=1.5,
            color=COLORS["line"],
            connectionstyle=connectionstyle,
        )
    )


def draw_framework(output_dir):
    fig, ax = plt.subplots(figsize=(14.5, 8.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # User/request side
    user_box = FancyBboxPatch(
        (0.035, 0.39),
        0.18,
        0.25,
        boxstyle="round,pad=0.015,rounding_size=0.018",
        linewidth=1.4,
        edgecolor=COLORS["line"],
        facecolor="white",
    )
    ax.add_patch(user_box)
    ax.text(0.125, 0.595, "1. Access Request", ha="center", va="center", fontsize=11.5, fontweight="bold")
    for i, line in enumerate(
        [
            "Identity information",
            "Behavior logs",
            "Historical risk records",
            "Environmental context",
        ]
    ):
        ax.text(0.055, 0.545 - i * 0.043, f"- {line}", ha="left", va="top", fontsize=9.5)

    # Main engine
    engine_x, engine_y, engine_w, engine_h = 0.275, 0.08, 0.44, 0.84
    engine = FancyBboxPatch(
        (engine_x, engine_y),
        engine_w,
        engine_h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        linewidth=1.6,
        edgecolor=COLORS["line"],
        facecolor="white",
    )
    ax.add_patch(engine)
    ax.add_patch(Rectangle((engine_x, engine_y + engine_h - 0.07), engine_w, 0.07, linewidth=0, facecolor=COLORS["dark"]))
    ax.text(
        engine_x + engine_w / 2,
        engine_y + engine_h - 0.035,
        "Access Control Engine",
        ha="center",
        va="center",
        fontsize=15,
        color="white",
        fontweight="bold",
    )

    box_x, box_w = engine_x + 0.03, engine_w - 0.06
    add_box(
        ax,
        box_x,
        0.725,
        box_w,
        0.125,
        "2. Risk Indicator Extraction",
        [
            "Role privilege; risk history decay; time activity deviation",
            "Geo-mobility anomaly; API compliance",
            "Abnormal requests; network fluctuation entropy",
        ],
        fs=8.5,
    )
    add_box(
        ax,
        box_x,
        0.55,
        box_w,
        0.13,
        "3. IT2FS-Based Fuzzy Modelling",
        [
            "Interval type-2 fuzzy membership",
            "FOU uncertainty representation",
            "Time-decayed fuzzy decision matrix",
        ],
        fs=8.5,
    )
    add_box(
        ax,
        box_x,
        0.37,
        box_w,
        0.135,
        "4. CRITIC-TOPSIS Risk Scoring",
        [
            "Constrained-blended CRITIC weighting",
            "TOPSIS distance computation",
            "Interpretable risk score q in [0, 1]",
        ],
        fs=8.5,
    )
    add_box(
        ax,
        box_x,
        0.205,
        box_w,
        0.12,
        "5. Supervised Risk-Level Calibration",
        [
            "Train-only calibration",
            "Risk score + normalized indicators",
            "Low / Medium / High risk mapping",
        ],
        fs=8.5,
    )

    arrow(ax, (0.215, 0.515), (engine_x, 0.515))
    ax.text(0.225, 0.555, "Raw access\nsignals", ha="left", va="center", fontsize=9.5)
    arrow(ax, (0.495, 0.725), (0.495, 0.68))
    arrow(ax, (0.495, 0.55), (0.495, 0.505))
    arrow(ax, (0.495, 0.37), (0.495, 0.325))

    # Right side policy/enforcement
    add_box(
        ax,
        0.78,
        0.53,
        0.19,
        0.23,
        "6. Dynamic Policy Matching",
        [
            "Static priority override",
            "Risk-based dynamic policy",
            "Policy conflict resolution",
        ],
        fs=8.8,
        face="#e9f0fb",
    )
    add_box(
        ax,
        0.78,
        0.21,
        0.19,
        0.25,
        "7. Enforcement and Feedback",
        [
            "Permit / secondary auth.",
            "Restrict / deny / quarantine",
            "Logging and continuous monitoring",
            "Risk feedback update",
        ],
        fs=8.4,
        face="#e9f0fb",
    )

    arrow(ax, (engine_x + engine_w, 0.265), (0.78, 0.645), connectionstyle="arc3,rad=0.08")
    ax.text(0.735, 0.47, "Risk level", ha="center", va="center", fontsize=9.5)
    arrow(ax, (0.875, 0.53), (0.875, 0.46))
    arrow(ax, (0.78, 0.30), (engine_x + engine_w, 0.19), connectionstyle="arc3,rad=-0.18")
    ax.text(0.71, 0.145, "Feedback", ha="center", va="center", fontsize=9.5)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "framework.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "framework.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw_framework(LATEX_DIR)
