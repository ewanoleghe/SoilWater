import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"
))
from soil_hydraulics.models import EnsembleModel


def _metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    resid = y_pred - y_true
    r2 = 1.0 - np.sum(resid ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    mae = float(np.mean(np.abs(resid)))
    bias = float(np.mean(resid))
    return {"r2": float(r2), "rmse": rmse, "mae": mae, "bias": bias, "n": len(y_true)}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(here, exist_ok=True)
    png_path = os.path.join(here, "fig5_parity.png")
    svg_path = os.path.join(here, "fig5_parity.svg")

    models_dir = os.path.join(here, "..", "..", "models")
    td = np.load(os.path.join(models_dir, "train_data.npz"))
    X, y, mask = td["X"], td["y"], td["mask"]
    rows_ok = mask.all(axis=1)
    X = X[rows_ok]; y = y[rows_ok]

    # ── Recreate the outer 80:20 split ────────────────────────
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Fit the validation model on X_tr (the same as train_data.py)
    print("Fitting validation model on 6,980 outer-training rows...")
    val_model = EnsembleModel(use_log_target=True).fit(X_tr, y_tr)

    # Predict on the outer held-out partition
    y_pred = val_model.predict(X_val)

    m = _metrics(y_val, y_pred)
    print("\nHeld-out evaluation metrics (1,746 rows):")
    for k, v in m.items():
        print(f"  {k:6s} = {v:.4f}" if isinstance(v, float) else f"  {k:6s} = {v}")

    # ── Plot ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6.8, 6.5), dpi=220, facecolor="white")

    # 1:1 reference line
    lo = min(y_val.min(), y_pred.min())
    hi = max(y_val.max(), y_pred.max())
    pad = 0.08 * (hi - lo)
    lo -= pad; hi += pad
    lo = max(lo, 1e-4)

    ax.plot([lo, hi], [lo, hi], color="#333", ls="--", lw=1.2,
            label="1:1 reference")

    # Scatter
    ax.scatter(y_val, y_pred, s=10, alpha=0.45, color="#1565c0",
               edgecolor="white", linewidth=0.3, label="Held-out samples (n = 1,746)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)

    ax.set_xlabel("Observed Ksat (cm h$^{-1}$)  [log$_{10}$ scale]", fontsize=11)
    ax.set_ylabel("Predicted Ksat (cm h$^{-1}$)  [log$_{10}$ scale]", fontsize=11)
    ax.set_title(
        "Observed versus predicted Ksat — outer held-out partition",
        fontsize=12, fontweight="bold",
    )
    ax.grid(True, which="major", alpha=0.25)

    # Metrics text box in the upper-left corner
    box = (
        f"$n$ = {m['n']:,}\n"
        f"$R^2$ = {m['r2']:.3f}\n"
        f"RMSE = {m['rmse']:.2f} cm h$^{{-1}}$\n"
        f"MAE = {m['mae']:.2f} cm h$^{{-1}}$\n"
        f"Bias = {m['bias']:+.2f} cm h$^{{-1}}$"
    )
    ax.text(
        0.03, 0.97, box,
        transform=ax.transAxes,
        va="top", ha="left",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                  edgecolor="#888", alpha=0.95),
    )

    ax.legend(fontsize=9, loc="lower right", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(png_path, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved: {png_path}")
    print(f"Saved: {svg_path}")


if __name__ == "__main__":
    main()