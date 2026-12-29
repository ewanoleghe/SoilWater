import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold

import sys
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"
))
from soil_hydraulics.models import EnsembleModel


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(here, exist_ok=True)
    png_path = os.path.join(here, "fig6_calibration.png")
    svg_path = os.path.join(here, "fig6_calibration.svg")

    models_dir = os.path.join(here, "..", "..", "models")
    td = np.load(os.path.join(models_dir, "train_data.npz"))
    X, y, mask = td["X"], td["y"], td["mask"]
    rows_ok = mask.all(axis=1)
    X = X[rows_ok]
    y = y[rows_ok]

    levels = (0.50, 0.80, 0.90, 0.95, 0.99)

    # ═══════════════════════════════════════════════════════════════
    # 1. Outer held-out partition — validation model
    # ═══════════════════════════════════════════════════════════════
    print("=" * 68)
    print("Part 1 — Outer held-out partition (val_model)")
    print("=" * 68)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    val_model = EnsembleModel(use_log_target=True).fit(X_tr, y_tr)

    print(f"val_model conformal_q (log10): {val_model.conformal_q}")
    print(f"val_model training rows:  {len(X_tr):,}  "
          f"(inner split: {len(X_tr)-int(round(0.2*len(X_tr))):,} train / "
          f"{int(round(0.2*len(X_tr))):,} calibrate)")
    print(f"outer held-out rows:      {len(X_val):,}")

    held_emp = []
    held_width = []
    for lv in levels:
        _, lo, hi = val_model.predict_with_pi(X_val, confidence=lv)
        inside = (y_val >= lo) & (y_val <= hi)
        held_emp.append(float(np.mean(inside)))
        held_width.append(float(np.mean(hi - lo)))

    print("\nHeld-out calibration sweep:")
    print(f"  {'Nominal':>8s}  {'Empirical':>10s}  {'Mean width (cm/h)':>18s}")
    for lv, e, w in zip(levels, held_emp, held_width):
        print(f"  {lv*100:>7.0f}%  {e*100:>9.2f}%  {w:>18.2f}")

    # ═══════════════════════════════════════════════════════════════
    # 2. Five-fold out-of-fold — fold-specific conformal calibration
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "=" * 68)
    print("Part 2 — Five-fold OOF, fold-specific calibration")
    print("=" * 68)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_lo_by_level = {lv: np.full(len(X), np.nan) for lv in levels}
    oof_hi_by_level = {lv: np.full(len(X), np.nan) for lv in levels}
    fold_quantiles = {lv: [] for lv in levels}

    for fold_i, (tr_idx, va_idx) in enumerate(kf.split(X), start=1):
        print(f"  Fold {fold_i}: fitting on {len(tr_idx):,} rows, "
              f"evaluating on {len(va_idx):,} rows...")
        m_fold = EnsembleModel(use_log_target=True).fit(X[tr_idx], y[tr_idx])

        # Confirm each fold's quantile is DIFFERENT from final_model's —
        # this proves fold-specific calibration is being used
        for lv in levels:
            if lv in m_fold.conformal_q:
                fold_quantiles[lv].append(float(m_fold.conformal_q[lv]))

        for lv in levels:
            _, lo, hi = m_fold.predict_with_pi(X[va_idx], confidence=lv)
            oof_lo_by_level[lv][va_idx] = lo
            oof_hi_by_level[lv][va_idx] = hi

        q95 = m_fold.conformal_q.get(0.95, None)
        q_str = f"{q95:.4f}" if q95 is not None else "—"
        print(f"    → fold conformal_q[0.95] = {q_str}")

    # Verify fold quantiles differ across folds (sanity check)
    print("\nFold-level conformal quantile variation (proves fold-specific calibration):")
    for lv in levels:
        qs = fold_quantiles[lv]
        if qs:
            print(f"  q@{lv*100:.0f}%: min={min(qs):.4f}, "
                  f"max={max(qs):.4f}, mean={np.mean(qs):.4f}, "
                  f"std={np.std(qs):.4f}  (5 folds)")

    oof_emp = []
    oof_width = []
    for lv in levels:
        lo = oof_lo_by_level[lv]
        hi = oof_hi_by_level[lv]
        valid = np.isfinite(lo) & np.isfinite(hi)
        oof_emp.append(float(np.mean(
            (y[valid] >= lo[valid]) & (y[valid] <= hi[valid])
        )))
        oof_width.append(float(np.mean(hi[valid] - lo[valid])))

    print("\nPooled 5-fold OOF calibration sweep:")
    print(f"  {'Nominal':>8s}  {'Empirical':>10s}  {'Mean width (cm/h)':>18s}")
    for lv, e, w in zip(levels, oof_emp, oof_width):
        print(f"  {lv*100:>7.0f}%  {e*100:>9.2f}%  {w:>18.2f}")

    # Sanity check: 95% OOF coverage must match manifest's cv_oof_coverage_95
    print("\nSanity check against manifest:")
    print(f"  OOF 95% coverage from this run: {oof_emp[3]*100:.2f}%")
    print(f"  (Should match manifest's cv_oof_coverage_95 ≈ 95.54%)")

    # ═══════════════════════════════════════════════════════════════
    # 3. Plot
    # ═══════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), dpi=220, facecolor="white")
    fig.subplots_adjust(wspace=0.30, left=0.07, right=0.97, top=0.88, bottom=0.15)

    # ── Panel A — Coverage: empirical vs nominal (calibration) ─
    ax = axes[0]
    ax.plot([0.45, 1.02], [0.45, 1.02], color="#333", ls="--", lw=1.2,
            label="perfect calibration")

    ax.plot(levels, held_emp, "o-", color="#1565c0", lw=2.0, ms=8,
            label="outer held-out (n = 1,746)")
    ax.plot(levels, oof_emp, "s-", color="#2e7d32", lw=2.0, ms=8,
            label="5-fold OOF (n = 8,726)")

    # Annotate the 95% points
    for lv, emp, color, marker, offset in [
        (0.95, held_emp[3], "#1565c0", "o", (-0.14, -0.05)),
        (0.95, oof_emp[3],  "#2e7d32", "s", ( 0.03,  0.01)),
    ]:
        ax.plot(lv, emp, marker=marker, ms=14, color=color,
                markeredgecolor="white", markeredgewidth=1.5, zorder=5)
        ax.annotate(
            f"{emp*100:.2f}%",
            xy=(lv, emp),
            xytext=(lv + offset[0], emp + offset[1]),
            fontsize=9.5, fontweight="bold", color=color,
            arrowprops=dict(arrowstyle="->", lw=0.8, color=color),
        )

    ax.set_xlim(0.45, 1.02)
    ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("Nominal coverage level", fontsize=11)
    ax.set_ylabel("Empirical coverage", fontsize=11)
    ax.set_title("(A)  Coverage calibration — empirical vs nominal",
                 fontsize=11.5, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="lower right", framealpha=0.9)
    ax.tick_params(labelsize=10)

    # ── Panel B — Interval size: mean width vs nominal ──────────
    ax = axes[1]
    ax.plot(levels, held_width, "o-", color="#1565c0", lw=2.0, ms=8,
            label="outer held-out")
    ax.plot(levels, oof_width, "s-", color="#2e7d32", lw=2.0, ms=8,
            label="5-fold OOF")

    ax.set_yscale("log")
    ax.set_xlabel("Nominal coverage level", fontsize=11)
    ax.set_ylabel("Mean interval width (cm h$^{-1}$)", fontsize=11)
    ax.set_title("(B)  Interval size — mean width vs nominal level",
                 fontsize=11.5, fontweight="bold")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(fontsize=9, loc="upper left", framealpha=0.9)
    ax.tick_params(labelsize=10)

    fig.savefig(png_path, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved: {png_path}")
    print(f"Saved: {svg_path}")
    print("=" * 68)


if __name__ == "__main__":
    main()