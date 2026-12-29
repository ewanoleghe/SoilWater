import argparse
import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from soil_hydraulics.models import EnsembleModel, FEATURE_NAMES

# ── Configuration ────────────────────────────────────────────
DATA_PATH = "data/my_soil_data.csv"   # Path to your CSV or Excel
TARGET = "ksat"                        # Target column name (cm/h)
OUT_DIR = "models"                     # Where to save model & train_data.npz
USE_LOG_TARGET = True                  # Set True if Ksat spans orders of magnitude
MIN_SUBSET_ROWS = 20                   # Min complete rows for full model
# ─────────────────────────────────────────────────────────────


def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train the SoilHydraPredict ensemble model."
    )
    parser.add_argument(
        "--cv", type=int, default=0,
        help="If > 0, run K-fold cross-validation with this many folds "
             "and record CV metrics in the manifest. Default: 0 (skip CV)."
    )
    parser.add_argument(
        "--cv-shuffle", action="store_true", default=True,
        help="Shuffle before K-fold splitting (default: True).",
    )
    parser.add_argument(
        "--no-cv-shuffle", dest="cv_shuffle", action="store_false",
        help="Do not shuffle before K-fold splitting.",
    )
    parser.add_argument(
        "--cv-nested", type=int, default=0,
        help="If > 0, run nested K-fold CV with this many outer folds "
             "and record nested metrics in the manifest. Uses a small "
             "default param grid unless --param-grid is provided."
    )
    parser.add_argument(
        "--cv-inner", type=int, default=3,
        help="Number of inner folds for nested CV (default: 3)."
    )
    parser.add_argument(
        "--param-grid", type=str, default=None,
        help="JSON string of a sklearn param_grid, e.g. "
             "'{\"xgb__max_depth\": [4, 6], \"lgbm__n_estimators\": [200, 300]}'. "
             "If omitted, a small default grid is used."
    )
    parser.add_argument(
        "--cv-scoring", type=str, default="neg_root_mean_squared_error",
        help="sklearn scoring string for the inner GridSearchCV "
             "(default: neg_root_mean_squared_error)."
    )
    parser.add_argument(
        "--label", type=str, default=None,
        help="Human-readable label for this model version (e.g., 'baseline')."
    )
    parser.add_argument(
        "--notes", type=str, default=None,
        help="Free-text notes for this model version."
    )
    parser.add_argument(
        "--no-register", action="store_true",
        help="Skip registering this run in the version registry."
    )
    args = parser.parse_args(argv)
    n_splits = int(args.cv)
    n_outer = int(args.cv_nested)
    n_inner = int(args.cv_inner)

    print(f"Loading dataset from: {DATA_PATH}")
    df = load_data(DATA_PATH)

    required_cols = FEATURE_NAMES + [TARGET]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}\n"
            f"Found: {list(df.columns)}"
        )

    X_df = df[FEATURE_NAMES].apply(pd.to_numeric, errors="coerce")
    y_ser = pd.to_numeric(df[TARGET], errors="coerce")

    valid_y = y_ser.notna()
    n_dropped = int((~valid_y).sum())
    if n_dropped > 0:
        print(f"Dropping {n_dropped} rows with missing target '{TARGET}'.")

    X_df = X_df[valid_y].reset_index(drop=True)
    y_ser = y_ser[valid_y].reset_index(drop=True)

    tex_cols = ["sand", "silt", "clay"]
    tex_complete = X_df[tex_cols].notna().all(axis=1)
    if tex_complete.any():
        tex_sum = X_df.loc[tex_complete, tex_cols].sum(axis=1)
        bad_tex = (tex_sum < 99.0) | (tex_sum > 101.0)
        if bad_tex.any():
            print(f"WARNING: {int(bad_tex.sum())} rows have sand+silt+clay outside [99, 101].")

    y_raw = y_ser.to_numpy(dtype=float)
    if USE_LOG_TARGET and np.any(y_raw <= 0):
        raise ValueError("USE_LOG_TARGET=True requires all Ksat > 0.")

    X_raw = X_df.to_numpy(dtype=float)
    mask = X_df.notna().to_numpy()
    y_arr = y_raw

    print(f"\nTotal valid rows: {len(X_raw)}")
    print("Feature availability:")
    for i, name in enumerate(FEATURE_NAMES):
        cnt = int(mask[:, i].sum())
        print(f"  {name:5s}: {cnt:5d} / {len(X_raw)} ({100*cnt/max(len(X_raw),1):.1f}%)")

    complete = mask.all(axis=1)
    n_complete = int(complete.sum())
    if n_complete >= MIN_SUBSET_ROWS:
        X_full = X_raw[complete]
        y_full = y_arr[complete]
        print(f"\nUsing {n_complete} complete rows for full {len(FEATURE_NAMES)}-feature model.")
    else:
        print(f"\nOnly {n_complete} complete rows (< {MIN_SUBSET_ROWS}); "
              "using median-filled matrix for full model.")
        medians = np.nanmedian(X_raw, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)
        X_full = np.where(np.isnan(X_raw), medians, X_raw)
        y_full = y_arr

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_full, y_full, test_size=0.2, random_state=42
    )
    print("\nFitting validation ensemble...")
    val_model = EnsembleModel(use_log_target=USE_LOG_TARGET).fit(X_tr, y_tr)
    val_pred, val_lo, val_hi = val_model.predict_with_pi(X_val, confidence=0.95)

    rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))
    mae = float(mean_absolute_error(y_val, val_pred))
    r2 = float(r2_score(y_val, val_pred))
    bias = float(np.mean(val_pred - y_val))
    coverage = float(np.mean((y_val >= val_lo) & (y_val <= val_hi)))

    print("\n── Validation Metrics ─────────────────────────────────")
    print(f"  R²                : {r2:.3f}")
    print(f"  RMSE              : {rmse:.4f} cm/h")
    print(f"  MAE               : {mae:.4f} cm/h")
    print(f"  Mean bias         : {bias:+.4f} cm/h")
    print(f"  95% PI coverage   : {100*coverage:.1f}%")
    print("───────────────────────────────────────────────────────")
    print("  (val_model was fitted on X_tr only; X_val is unseen — valid held-out)")

    # ── Optional K-fold cross-validation ──────────────────────
    cv_result = None
    if n_splits >= 2:
        try:
            from soil_hydraulics.cv import kfold_cv

            print(f"\nRunning {n_splits}-fold cross-validation "
                  f"(shuffle={args.cv_shuffle}, seed=42)...")
            cv_result = kfold_cv(
                X_full, y_full,
                model_factory=lambda: EnsembleModel(use_log_target=USE_LOG_TARGET),
                n_splits=n_splits,
                shuffle=args.cv_shuffle,
                random_state=42,
                confidence=0.95,
            )

            print(f"\n── {n_splits}-fold CV Results ─────────────────────────")
            print(f"  {'Fold':>4s}  {'R²':>8s}  {'RMSE':>8s}  {'MAE':>8s}  "
                  f"{'Bias':>8s}  {'Cov95':>7s}")
            for f in cv_result["folds"]:
                print(
                    f"  {f['fold']:>4d}  {f['r2']:>8.3f}  {f['rmse']:>8.4f}  "
                    f"{f['mae']:>8.4f}  {f['bias']:>+8.4f}  {f['coverage']*100:>6.1f}%"
                )
            s = cv_result["summary"]
            om = cv_result["oof_metrics"]
            print("  " + "-" * 56)
            print(
                f"  mean  {s['r2']['mean']:>8.3f}  {s['rmse']['mean']:>8.4f}  "
                f"{s['mae']['mean']:>8.4f}  {s['bias']['mean']:>+8.4f}  "
                f"{s['coverage']['mean']*100:>6.1f}%"
            )
            print(
                f"  std   {s['r2']['std']:>8.3f}  {s['rmse']['std']:>8.4f}  "
                f"{s['mae']['std']:>8.4f}  {s['bias']['std']:>+8.4f}  "
                f"{s['coverage']['std']*100:>6.1f}%"
            )
            print("  " + "-" * 56)
            print(
                f"  OOF pooled: R²={om['r2']:.3f}, RMSE={om['rmse']:.4f}, "
                f"MAE={om['mae']:.4f}, Bias={om['bias']:+.4f}, "
                f"Cov95={om['coverage']*100:.1f}%"
            )
            print("───────────────────────────────────────────────────────")

            # ── Out-of-fold interval widths (genuinely out-of-sample) ──
            try:
                y_oof = np.asarray(cv_result["oof_true"], dtype=float)
                lo_oof = np.asarray(cv_result["oof_lo"], dtype=float)
                hi_oof = np.asarray(cv_result["oof_hi"], dtype=float)
                valid = np.isfinite(y_oof) & np.isfinite(lo_oof) & np.isfinite(hi_oof)
                widths_oof = hi_oof[valid] - lo_oof[valid]
                cov_oof = float(np.mean(
                    (y_oof[valid] >= lo_oof[valid]) &
                    (y_oof[valid] <= hi_oof[valid])
                ))
                print("\n── 5-fold Out-of-Fold Interval Performance ──────────────────")
                print(f"  OOF empirical coverage (95%) : {cov_oof*100:.2f}%")
                print(f"  OOF mean PI width (cm/h)     : {float(np.mean(widths_oof)):.2f}")
                print(f"  OOF median PI width (cm/h)   : {float(np.median(widths_oof)):.2f}")
                print(f"  n_oof                        : {int(valid.sum())}")
                print("─────────────────────────────────────────────────────────────")
                cv_result["oof_interval_width_mean"] = float(np.mean(widths_oof))
                cv_result["oof_interval_width_median"] = float(np.median(widths_oof))
            except Exception as e:
                print(f"OOF interval-width computation skipped: {e}")

        except Exception as e:
            print(f"K-fold CV skipped: {e}")
            cv_result = None

    # ── Optional nested cross-validation ──────────────────────
    nested_result = None
    if n_outer >= 2:
        try:
            import json as _json
            from soil_hydraulics.cv import nested_cv

            if args.param_grid:
                param_grid = _json.loads(args.param_grid)
            else:
                param_grid = {
                    "xgb__max_depth": [4, 6],
                    "lgbm__n_estimators": [200, 300],
                }

            print(f"\nRunning nested CV: {n_outer} outer x {n_inner} inner folds...")
            print(f"  param_grid: {param_grid}")
            nested_result = nested_cv(
                X_full, y_full,
                model_factory=lambda: EnsembleModel(
                    use_log_target=USE_LOG_TARGET
                ),
                param_grid=param_grid,
                n_outer=n_outer,
                n_inner=n_inner,
                shuffle=args.cv_shuffle,
                random_state=42,
                confidence=0.95,
                scoring=args.cv_scoring,
                verbose=False,
            )

            print(f"\n── Nested CV Results ({n_outer} outer x {n_inner} inner) ──")
            print(f"  {'Fold':>4s}  {'R²':>8s}  {'RMSE':>8s}  {'MAE':>8s}  "
                  f"{'Cov95':>7s}  best_params")
            for f in nested_result["outer_folds"]:
                print(
                    f"  {f['fold']:>4d}  {f['r2']:>8.3f}  {f['rmse']:>8.4f}  "
                    f"{f['mae']:>8.4f}  {f['coverage']*100:>6.1f}%  "
                    f"{f['best_params']}"
                )
            s = nested_result["summary"]
            om = nested_result["oof_metrics"]
            print("  " + "-" * 60)
            print(
                f"  mean  {s['r2']['mean']:>8.3f}  {s['rmse']['mean']:>8.4f}  "
                f"{s['mae']['mean']:>8.4f}  {s['coverage']['mean']*100:>6.1f}%"
            )
            print(
                f"  std   {s['r2']['std']:>8.3f}  {s['rmse']['std']:>8.4f}  "
                f"{s['mae']['std']:>8.4f}  {s['coverage']['std']*100:>6.1f}%"
            )
            print(
                f"  OOF pooled: R²={om['r2']:.3f}, RMSE={om['rmse']:.4f}, "
                f"MAE={om['mae']:.4f}, Cov95={om['coverage']*100:.1f}%"
            )
            print("───────────────────────────────────────────────────────")
        except Exception as e:
            import traceback as _tb
            print(f"Nested CV skipped: {e}")
            _tb.print_exc()
            nested_result = None

    # Final model on all complete rows
    print(f"\nFitting final model on {len(X_full)} rows...")
    final_model = EnsembleModel(use_log_target=USE_LOG_TARGET).fit(X_full, y_full)

    os.makedirs(OUT_DIR, exist_ok=True)
    final_model.save(OUT_DIR)
    np.savez(
        os.path.join(OUT_DIR, "train_data.npz"),
        X=X_raw,
        y=y_arr,
        mask=mask,
        use_log_target=np.array([USE_LOG_TARGET], dtype=bool),
    )

    print(f"\nSaved model & train_data.npz to '{OUT_DIR}/'")
    print(f"residual_std (model space) = {final_model.residual_std:.4f}")

    # ── Stored conformal quantiles (descriptive, not an independent check) ──
    # These quantiles were computed inside EnsembleModel.fit() from its
    # internal 80:20 held-out split. They are legitimate split-conformal
    # quantiles from that internal split, but they are NOT independently
    # validated here against an external test set — the 5-fold CV above is
    # the out-of-sample coverage evidence.
    try:
        cq = getattr(final_model, "conformal_q", {}) or {}
        if cq:
            print("\n── Stored Conformal Quantiles (log10 space) ─────────────────")
            for k in sorted(cq):
                print(f"  q ({int(k*100)}%) : {cq[k]:.4f}")
            print("  (computed from the model's internal 80:20 held-out split)")
            print("────────────────────────────────────────────────────────────")
        else:
            print("No conformal quantiles stored on final_model.")
    except Exception as e:
        print(f"Conformal quantile print skipped: {e}")

    # ── Write reproducibility manifest ──────────────────────────
    try:
        from soil_hydraulics.manifest import build_manifest, save_manifest

        metrics = {
            "r2": r2,
            "rmse": rmse,
            "mae": mae,
            "bias": bias,
            "coverage_95": coverage,
            "n": int(len(y_val)),
        }
        if cv_result is not None:
            om = cv_result["oof_metrics"]
            metrics["cv_oof_r2"] = float(om["r2"])
            metrics["cv_oof_rmse"] = float(om["rmse"])
            metrics["cv_oof_mae"] = float(om["mae"])
            metrics["cv_oof_bias"] = float(om["bias"])
            metrics["cv_oof_coverage_95"] = float(om["coverage"])
            metrics["cv_n_splits"] = int(cv_result["n_splits"])
            if "oof_interval_width_mean" in cv_result:
                metrics["cv_oof_pi_width_mean"] = float(cv_result["oof_interval_width_mean"])
                metrics["cv_oof_pi_width_median"] = float(cv_result["oof_interval_width_median"])
        if nested_result is not None:
            nom = nested_result["oof_metrics"]
            metrics["nested_oof_r2"] = float(nom["r2"])
            metrics["nested_oof_rmse"] = float(nom["rmse"])
            metrics["nested_oof_mae"] = float(nom["mae"])
            metrics["nested_oof_bias"] = float(nom["bias"])
            metrics["nested_oof_coverage_95"] = float(nom["coverage"])
            metrics["nested_n_outer"] = int(nested_result["n_outer"])
            metrics["nested_n_inner"] = int(nested_result["n_inner"])

        conformal_quantiles = {
            str(k): float(v)
            for k, v in (getattr(final_model, "conformal_q", {}) or {}).items()
        }

        _cv_manifest = None
        if cv_result is not None:
            try:
                from soil_hydraulics.cv import cv_to_manifest
                _cv_manifest = cv_to_manifest(cv_result)
            except Exception:
                _cv_manifest = None

        _nested_manifest = None
        if nested_result is not None:
            try:
                from soil_hydraulics.cv import nested_cv_to_manifest
                _nested_manifest = nested_cv_to_manifest(nested_result)
            except Exception:
                _nested_manifest = None

        if nested_result is not None:
            validation_split_str = f"nested_{n_outer}x{n_inner}_seed42"
        elif cv_result is not None:
            validation_split_str = f"{n_splits}-fold_cv_shuffle{args.cv_shuffle}_seed42"
        else:
            validation_split_str = "random_80_20_seed_42"

        manifest = build_manifest(
            X_train=X_full,
            y_train=y_full,
            feature_names=FEATURE_NAMES,
            use_log_target=USE_LOG_TARGET,
            residual_std=float(getattr(final_model, "residual_std", 0.0)),
            metrics=metrics,
            model_path=os.path.join(OUT_DIR, "ensemble.pkl"),
            train_data_path=os.path.join(OUT_DIR, "train_data.npz"),
            extra={
                "pi_method": "split_conformal_plus_normality_fallback",
                "pi_conformal_quantiles": conformal_quantiles,
                "validation_split": validation_split_str,
                "cv": _cv_manifest,
                "nested_cv": _nested_manifest,
                "n_complete_rows": int(n_complete),
                "n_total_rows": int(len(X_raw)),
                "target_column": TARGET,
                "data_path": DATA_PATH,
            },
        )
        path = save_manifest(manifest, directory=OUT_DIR)
        print(f"Manifest written: {path}")
    except Exception as e:
        print(f"Manifest generation skipped: {e}")

    # ── Register this run in the version registry ────────────
    if not args.no_register:
        try:
            from soil_hydraulics.registry import register_version

            entry = register_version(
                models_dir=OUT_DIR,
                label=args.label or None,
                notes=args.notes or "",
                activate=True,
            )
            print(
                f"Registered version: {entry['version_id']} "
                f"(label={entry['label']}, active=True)"
            )
        except Exception as e:
            print(f"Registry registration skipped: {e}")


if __name__ == "__main__":
    main()