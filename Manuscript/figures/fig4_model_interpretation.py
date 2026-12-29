import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"
))
from soil_hydraulics.models import EnsembleModel, FEATURE_NAMES


def _permutation_importance(model, X, y, n_repeats=10, random_state=42):
    """Model-agnostic permutation importance (ΔRMSE)."""
    rng = np.random.default_rng(random_state)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    base_pred = model.predict(X)
    base_rmse = float(np.sqrt(np.mean((y - base_pred) ** 2)))

    imps = np.zeros((X.shape[1], n_repeats))
    for j in range(X.shape[1]):
        for r in range(n_repeats):
            X_perm = X.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            rmse = float(np.sqrt(np.mean((y - model.predict(X_perm)) ** 2)))
            imps[j, r] = rmse - base_rmse
    return imps.mean(axis=1), imps.std(axis=1), base_rmse


def _native_importance(model):
    """Weighted native tree importance from RF + XGB + LGBM."""
    parts = []
    weights = getattr(model, "weights", None)
    for i, name in enumerate(("rf", "xgb", "lgbm")):
        est = getattr(model, name, None)
        if est is None:
            continue
        fi = getattr(est, "feature_importances_", None)
        if fi is None:
            continue
        fi = np.asarray(fi, dtype=float)
        if fi.sum() > 0:
            fi = fi / fi.sum()
        w = float(weights[i]) if weights is not None and i < len(weights) else 1.0
        parts.append(w * fi)
    if not parts:
        return None
    combined = np.sum(parts, axis=0)
    if combined.sum() > 0:
        combined = combined / combined.sum()
    return combined


def _partial_dependence(model, X_ref, feature_idx, grid):
    """Classical Friedman partial dependence: average prediction
    as feature j varies over grid, averaged over all rows in X_ref."""
    out = np.empty(len(grid))
    for k, v in enumerate(grid):
        X_mod = X_ref.copy()
        X_mod[:, feature_idx] = v
        out[k] = float(np.mean(model.predict(X_mod)))
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(here, exist_ok=True)
    png_path = os.path.join(here, "fig4_model_interpretation.png")
    svg_path = os.path.join(here, "fig4_model_interpretation.svg")

    # ── Load the trained model + training data ────────────────
    models_dir = os.path.join(here, "..", "..", "models")
    model = EnsembleModel.load(models_dir)

    td = np.load(os.path.join(models_dir, "train_data.npz"))
    X = td["X"]
    y = td["y"]
    mask = td["mask"] if "mask" in td.files else np.ones_like(X, dtype=bool)

    rows_ok = mask.all(axis=1)
    X = X[rows_ok]
    y = y[rows_ok]

    # ── Compute native + permutation importance ──────────────
    native = _native_importance(model)
    perm_mean, perm_std, base_rmse = _permutation_importance(model, X, y)

    # ── Print the exact numbers for the caption ──────────────
    print("─" * 68)
    print("Figure 4 — values for the caption")
    print("─" * 68)
    print(f"Training rows used: {len(X):,}")
    print(f"Permutation baseline RMSE = {base_rmse:.4f} cm/h")
    print("  (NOTE: this is the IN-SAMPLE training-data RMSE — NOT the")
    print("   held-out 22.67 cm/h from §8.1 and NOT the pooled OOF 25.28 cm/h")
    print("   from §8.4. Paste this exact value into the caption.)")
    if native is not None:
        print("\nNative tree importance (weighted 1/3 RF + 1/3 XGB + 1/3 LGBM,")
        print("renormalized to sum to 1):")
        for i, name in enumerate(FEATURE_NAMES):
            print(f"  {name:5s}: {native[i]:.4f}")
        print(f"  sum  : {native.sum():.4f}")
    print("\nPermutation importance (ΔRMSE, mean ± std over 10 repeats):")
    for i, name in enumerate(FEATURE_NAMES):
        print(f"  {name:5s}: {perm_mean[i]:.4f} ± {perm_std[i]:.4f}")
    print("─" * 68)

    # ── PDP reference subsample (500 rows for speed) ─────────
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X), size=min(500, len(X)), replace=False)
    X_ref = X[idx]

    # ── Figure: 2 rows × 3 cols ──────────────────────────────
    fig = plt.figure(figsize=(12.5, 7.4), dpi=220, facecolor="white")
    gs = fig.add_gridspec(
        2, 3, height_ratios=[1.1, 1.0],
        hspace=0.42, wspace=0.28,
        left=0.07, right=0.97, top=0.92, bottom=0.10,
    )

    # ── Panel A — Native feature importance (top, spans cols 0–1) ─
    ax_imp = fig.add_subplot(gs[0, :2])
    labels = FEATURE_NAMES
    order = np.argsort(native)[::-1] if native is not None else np.arange(len(labels))
    y_pos = np.arange(len(labels))
    colors = ["#1565c0", "#1976d2", "#2196f3", "#42a5f5", "#64b5f6", "#90caf9"]

    ax_imp.barh(
        y_pos,
        [native[i] if native is not None else 0 for i in order],
        color=[colors[i % len(colors)] for i in range(len(order))],
        edgecolor="black", linewidth=0.4,
    )
    ax_imp.set_yticks(y_pos)
    ax_imp.set_yticklabels([labels[i] for i in order], fontsize=10)
    ax_imp.invert_yaxis()
    ax_imp.set_xlabel("Normalized native importance", fontsize=10)
    ax_imp.set_title(
        "(A)  Native tree importance — equal-weighted RF + XGBoost + LightGBM",
        fontsize=11.5, fontweight="bold",
    )
    ax_imp.grid(True, axis="x", alpha=0.3)
    ax_imp.tick_params(labelsize=9)

    # ── Panel B — Permutation importance (top, right 1/3) ────
    ax_perm = fig.add_subplot(gs[0, 2])
    ax_perm.barh(
        y_pos,
        [perm_mean[i] for i in order],
        xerr=[perm_std[i] for i in order],
        color="#2e7d32", edgecolor="black", linewidth=0.4,
        error_kw=dict(ecolor="#555", lw=1.0, capsize=3),
    )
    ax_perm.set_yticks(y_pos)
    ax_perm.set_yticklabels([labels[i] for i in order], fontsize=10)
    ax_perm.invert_yaxis()
    ax_perm.set_xlabel(r"$\Delta$RMSE after permutation", fontsize=10)
    ax_perm.set_title(
        "(B)  Permutation importance",
        fontsize=11.5, fontweight="bold",
    )
    ax_perm.grid(True, axis="x", alpha=0.3)
    ax_perm.tick_params(labelsize=9)

    # ── Panel C — Partial-dependence (bottom row, 3 columns) ──
    # Order matches the caption: sand, silt, clay
    pd_feats = [0, 1, 2]
    for k, fi in enumerate(pd_feats):
        ax = fig.add_subplot(gs[1, k])
        col = X[:, fi]
        lo, hi = float(np.percentile(col, 2)), float(np.percentile(col, 98))
        grid = np.linspace(lo, hi, 40)
        pd_vals = _partial_dependence(model, X_ref, fi, grid)

        ax.plot(grid, pd_vals, color="#ef6c00", lw=2.2)
        ax.fill_between(grid, pd_vals, alpha=0.15, color="#ef6c00")
        ax.set_xlabel(f"{labels[fi]} (%)", fontsize=10)
        ax.set_ylabel(r"Predicted Ksat (cm h$^{-1}$)", fontsize=10)
        ax.set_title(
            f"({chr(ord('C') + k)})  PDP — {labels[fi]}",
            fontsize=11.5, fontweight="bold",
        )
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=9)
        ax.set_yscale("log")

    # ── Bottom annotation ────────────────────────────────────
    fig.text(
        0.5, 0.015,
        f"Model: equal-weight RF + XGB + LGBM ensemble, trained on {len(X):,} SoilKsatDB rows.  "
        f"Permutation baseline RMSE = {base_rmse:.2f} cm h$^{{-1}}$.  "
        "Visualizations are descriptive, not causal.",
        ha="center", fontsize=8.5, color="#333",
    )

    fig.savefig(png_path, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved: {png_path}")
    print(f"Saved: {svg_path}")


if __name__ == "__main__":
    main()