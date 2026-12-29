import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Use the same van Genuchten / Mualem functions the deployed app uses
import sys
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"
))
from soil_hydraulics.vg_model import van_genuchten_theta, van_genuchten_k


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(here, exist_ok=True)
    png_path = os.path.join(here, "fig2_hydraulic_curves.png")
    svg_path = os.path.join(here, "fig2_hydraulic_curves.svg")

    # Illustrative parameters — state these in the caption
    theta_r = 0.02   # residual water content
    theta_s = 0.45   # saturated water content
    alpha   = 0.02   # cm^-1
    n       = 1.5    # shape parameter
    ksat    = 1.0    # cm/h

    # Pressure head |h| in cm
    h = np.logspace(-1, 3.5, 300)
    theta = van_genuchten_theta(h, theta_r, theta_s, alpha, n)
    k     = van_genuchten_k(h, ksat, theta_r, theta_s, alpha, n)

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.4), dpi=220, facecolor="white"
    )
    fig.subplots_adjust(wspace=0.32, left=0.08, right=0.97, top=0.88, bottom=0.16)

    # ── Panel A — van Genuchten water-retention curve ──────────
    ax = axes[0]
    ax.semilogx(h, theta, color="#1565c0", lw=2.2)
    ax.set_xlabel(r"Suction $|h|$ (cm)", fontsize=11)
    ax.set_ylabel(r"Volumetric water content $\theta$", fontsize=11)
    ax.set_title(
        "van Genuchten water-retention curve", fontsize=12, fontweight="bold"
    )
    ax.set_ylim(0, theta_s + 0.03)
    ax.set_xlim(h.min(), h.max())
    ax.grid(True, which="major", alpha=0.3)
    ax.tick_params(labelsize=10)

    # Annotate θs and θr — right edge, bold black
    ax.axhline(theta_s, color="#555", ls="--", lw=0.8, alpha=0.6)
    ax.axhline(theta_r, color="#555", ls="--", lw=0.8, alpha=0.6)
    ax.text(h.max() * 0.98, theta_s, r"$\mathbf{\theta_s = 0.45}$  ",
            va="bottom", ha="right", fontsize=9,
            fontweight="bold", color="black")
    ax.text(h.max() * 0.98, theta_r, r"$\mathbf{\theta_r = 0.02}$  ",
            va="bottom", ha="right", fontsize=9,
            fontweight="bold", color="black")

    # ── Panel B — Mualem–van Genuchten K(h) ─────────────────────
    ax = axes[1]
    ax.loglog(h, k, color="#2e7d32", lw=2.2)
    ax.set_xlabel(r"Suction $|h|$ (cm)", fontsize=11)
    ax.set_ylabel(r"Hydraulic conductivity $K(h)$ (cm h$^{-1}$)", fontsize=11)
    ax.set_title(
        "Mualem–van Genuchten hydraulic conductivity", fontsize=12, fontweight="bold"
    )
    ax.set_xlim(h.min(), h.max())
    ax.grid(True, which="major", alpha=0.3)
    ax.tick_params(labelsize=10)

    # Annotate Ksat — BELOW the dashed line (was *1.1 above; now *0.9 below)
    ax.axhline(ksat, color="#555", ls="--", lw=0.8, alpha=0.6)
    ax.text(h.max() * 0.98, ksat * 0.9, r"$\mathbf{K_{sat} = 1.0}$ cm h$^{-1}$  ",
            va="top", ha="right", fontsize=9,
            fontweight="bold", color="black")

    # Small parameter block at bottom of the figure
    fig.text(
        0.5, 0.03,
        "Illustrative parameter set:  "
        r"$\theta_r = 0.02$, $\theta_s = 0.45$, "
        r"$\alpha = 0.02$ cm$^{-1}$, $n = 1.5$, "
        r"$K_{sat} = 1.0$ cm h$^{-1}$",
        ha="center", fontsize=9.5, color="#333",
    )

    fig.savefig(png_path, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {svg_path}")


if __name__ == "__main__":
    main()