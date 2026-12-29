import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Use the same ADR function the deployed app uses
import sys
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"
))
from soil_hydraulics.transport import adr_1d_analytic


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(here, exist_ok=True)
    png_path = os.path.join(here, "fig3_transport_scenario.png")
    svg_path = os.path.join(here, "fig3_transport_scenario.svg")

    # ── Illustrative scenario parameters ──────────────────────
    # (Use the same illustrative set the deployed software would use)
    v     = 0.30          # pore-water velocity (cm/h)
    D     = 10.0          # dispersion coefficient (cm^2/h)
    R     = 3.0           # retardation factor (linear equilibrium sorption)
    lam   = 0.0005        # first-order decay coefficient (1/h); t_1/2 ~ 1386 h
    c0    = 1.0           # source concentration (dimensionless or mg/L)
    x     = 100.0         # observation distance (cm)
    t_max = 1500.0        # simulation time horizon (h)

    t = np.linspace(1e-3, t_max, 500)

    # Use the deployed analytic ADR function
    C_adv = adr_1d_analytic(x, t, v, D, R, lam, c0)

    # Also compute a no-retardation, no-decay case for contrast
    C_ref = adr_1d_analytic(x, t, v, D, 1.0, 0.0, c0)

    # Concentration profile at a fixed time
    t_eval = 800.0  # h
    x_grid = np.linspace(1.0, 400.0, 500)
    C_x = adr_1d_analytic(x_grid, np.full_like(x_grid, t_eval),
                          v, D, R, lam, c0)
    C_x_ref = adr_1d_analytic(x_grid, np.full_like(x_grid, t_eval),
                              v, D, 1.0, 0.0, c0)

    # ── Figure ────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=220, facecolor="white")
    fig.subplots_adjust(wspace=0.30, left=0.08, right=0.97, top=0.88, bottom=0.18)

    # ── Panel A — breakthrough curve at x = 100 cm ────────────
    ax = axes[0]
    ax.plot(t, C_ref, color="#888", lw=1.6, ls="--",
            label=r"reference ($R=1$, $\lambda=0$)")
    ax.plot(t, C_adv, color="#1565c0", lw=2.2,
            label=r"screening scenario ($R=3$, $\lambda=5\times10^{-4}$ h$^{-1}$)")
    ax.set_xlabel("Time $t$ (h)", fontsize=11)
    ax.set_ylabel("Relative concentration $C / C_0$", fontsize=11)
    ax.set_title(f"Breakthrough curve at $x = {x:.0f}$ cm",
                 fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(t.min(), t.max())
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=10)
    ax.legend(fontsize=9, loc="lower right", framealpha=0.9)

    # Mark travel time for retarded front
    t_peak = x * R / v
    ax.axvline(t_peak, color="#c62828", ls=":", lw=1.2, alpha=0.7)
    ax.text(t_peak, 0.92, f"  $t_{{peak}} \\approx {t_peak:.0f}$ h",
            fontsize=9, color="#c62828", fontweight="bold")

    # ── Panel B — concentration profile at t = 800 h ──────────
    ax = axes[1]
    ax.plot(x_grid, C_x_ref, color="#888", lw=1.6, ls="--",
            label=r"reference ($R=1$, $\lambda=0$)")
    ax.plot(x_grid, C_x, color="#2e7d32", lw=2.2,
            label=r"screening scenario ($R=3$, $\lambda=5\times10^{-4}$ h$^{-1}$)")
    ax.set_xlabel("Distance $x$ (cm)", fontsize=11)
    ax.set_ylabel("Relative concentration $C / C_0$", fontsize=11)
    ax.set_title(f"Concentration profile at $t = {t_eval:.0f}$ h",
                 fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(x_grid.min(), x_grid.max())
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=10)
    ax.legend(fontsize=9, loc="upper right", framealpha=0.9)

    # ── Parameter block at bottom ─────────────────────────────
    fig.text(
        0.5, 0.03,
        "Illustrative scenario: "
        r"$v = 0.30$ cm h$^{-1}$, $D = 10$ cm$^2$ h$^{-1}$, "
        r"$R = 3$, $\lambda = 5\times10^{-4}$ h$^{-1}$, $C_0 = 1.0$",
        ha="center", fontsize=9, color="#333",
    )

    fig.savefig(png_path, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {svg_path}")


if __name__ == "__main__":
    main()