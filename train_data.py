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


def main():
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

    # Validate texture sum = 100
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

    # Full model uses complete rows if enough, else median-filled fallback
    complete = mask.all(axis=1)
    n_complete = int(complete.sum())
    if n_complete >= MIN_SUBSET_ROWS:
        X_full = X_raw[complete]
        y_full = y_arr[complete]
        print(f"\nUsing {n_complete} complete rows for full 8-feature model.")
    else:
        print(f"\nOnly {n_complete} complete rows (< {MIN_SUBSET_ROWS}); "
              "using median-filled matrix for full model.")
        medians = np.nanmedian(X_raw, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)
        X_full = np.where(np.isnan(X_raw), medians, X_raw)
        y_full = y_arr

    # Validation metrics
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


if __name__ == "__main__":
    main()