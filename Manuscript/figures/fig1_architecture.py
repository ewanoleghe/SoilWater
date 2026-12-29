import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(here, exist_ok=True)
    png_path = os.path.join(here, "fig1_architecture.png")
    svg_path = os.path.join(here, "fig1_architecture.svg")

    fig, ax = plt.subplots(figsize=(11, 13))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis("off")

    def box(x, y, w, h, text, color="#e3f2fd", edge="#1565c0", fontsize=12):
        ax.add_patch(patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.15",
            facecolor=color, edgecolor=edge, linewidth=1.8,
        ))
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fontsize,
            linespacing=1.4,
        )

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", lw=1.8, color="#333"),
        )

    # ── Top-to-bottom data flow ────────────────────────────────
    box(1, 12.5, 8, 0.85,
        "SOIL PROPERTY DATA\nSand · Silt · Clay · BD · OM · pH",
        "#e8eaf6", "#3949ab", fontsize=13)
    box(1, 11.1, 8, 0.85,
        "DATA PREPROCESSING\nValidation · Imputation · Scaling",
        "#f5f5f5", "#616161", fontsize=13)
    box(1, 9.3, 8, 1.3,
        "MACHINE-LEARNING ENSEMBLE\nRandom Forest · XGBoost · LightGBM\n(equal-weight average)",
        "#e3f2fd", "#1565c0", fontsize=13)
    box(2.5, 8.0, 5, 0.9,
        "PREDICTED Ksat\npoint estimate + 95% PI",
        "#e8f5e9", "#2e7d32", fontsize=13)

    # ── Downstream branches ────────────────────────────────────
    box(0.4, 6.0, 4.2, 1.5,
        "SOIL HYDRAULIC\nCHARACTERIZATION\nvan Genuchten retention\nMualem–van Genuchten K(h)",
        "#fff3e0", "#ef6c00", fontsize=12)
    box(5.4, 6.0, 4.2, 1.5,
        "CONTAMINANT TRANSPORT\n1D ADR\nParticle attachment\nNAPL screening",
        "#fce4ec", "#ad1457", fontsize=12)

    box(1, 4.5, 8, 0.95,
        "VISUALIZATION & REPORTING\nCurves · 3D surfaces · PDF · CSV",
        "#f3e5f5", "#6a1b9a", fontsize=13)

    # ── Access layers ──────────────────────────────────────────
    box(0.2, 2.8, 4.5, 0.9,
        "Streamlit Interface\n(interactive UI)",
        "#fff8e1", "#f57f17", fontsize=13)
    box(5.3, 2.8, 4.5, 0.9,
        "FastAPI Service\n(/predict · /versions · /manifest)",
        "#fff8e1", "#f57f17", fontsize=13)

    # ── Provenance layer ───────────────────────────────────────
    box(0.2, 1.0, 4.5, 0.9,
        "MODEL REGISTRY\nversion snapshots",
        "#eceff1", "#37474f", fontsize=13)
    box(5.3, 1.0, 4.5, 0.9,
        "REPRODUCIBILITY MANIFEST\nSHA-256 · metrics · quantiles",
        "#eceff1", "#37474f", fontsize=13)

    # ── Main vertical arrows ───────────────────────────────────
    arrow(5, 12.5, 5, 11.95)   # data → preprocess
    arrow(5, 11.1, 5, 10.6)    # preprocess → ensemble
    arrow(5, 9.3, 5, 8.9)      # ensemble → Ksat
    arrow(5, 8.0, 2.5, 7.5)    # Ksat → hydraulic
    arrow(5, 8.0, 7.5, 7.5)    # Ksat → transport
    arrow(2.5, 6.0, 5, 5.45)   # hydraulic → viz
    arrow(7.5, 6.0, 5, 5.45)   # transport → viz

    # ── Dashed access-layer connections ────────────────────────
    ax.annotate(
        "", xy=(4.6, 8.0), xytext=(2.45, 3.7),
        arrowprops=dict(arrowstyle="->", lw=1.4, color="#f57f17", ls="--"),
    )
    ax.annotate(
        "", xy=(5.4, 8.0), xytext=(7.55, 3.7),
        arrowprops=dict(arrowstyle="->", lw=1.4, color="#f57f17", ls="--"),
    )

    # ── Dotted provenance link ─────────────────────────────────
    ax.annotate(
        "", xy=(5, 9.5), xytext=(5, 1.9),
        arrowprops=dict(arrowstyle="-", lw=1.4, color="#37474f", ls=":"),
    )

    plt.tight_layout()
    fig.savefig(png_path, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {svg_path}")


if __name__ == "__main__":
    main()