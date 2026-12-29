import hashlib
import json
import os
import platform
from datetime import datetime

import numpy as np


MANIFEST_VERSION = "1.0"


# ─────────────────────────────────────────────────────────────
# Hashing helpers
# ─────────────────────────────────────────────────────────────
def _hash_array(arr) -> str:
    """SHA-256 of a numpy array (bytes). Returns first 16 hex chars."""
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def _hash_file(path: str) -> str:
    """SHA-256 of a file's contents. Returns first 16 hex chars."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# ─────────────────────────────────────────────────────────────
# Build manifest
# ─────────────────────────────────────────────────────────────
def build_manifest(
    X_train,
    y_train,
    feature_names,
    use_log_target,
    residual_std,
    metrics=None,
    model_path=None,
    train_data_path=None,
    extra=None,
):
    """
    Build a reproducibility manifest dict.

    Parameters
    ----------
    X_train, y_train : ndarray
        Training data used to fit the model.
    feature_names : list[str]
        Ordered list of feature column names.
    use_log_target : bool
        Whether the target was log10-transformed during training.
    residual_std : float
        Residual standard deviation (in model space — log10 if use_log_target).
    metrics : dict or None
        Optional dict of held-out metrics (R², RMSE, MAE, bias).
    model_path : str or None
        Path to the saved model pickle (hashed for provenance).
    train_data_path : str or None
        Path to the saved training data npz (hashed for provenance).
    extra : dict or None
        Additional key/value metadata to merge into the manifest.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": {
            "use_log_target": bool(use_log_target),
            "residual_std": float(residual_std),
            "model_hash": _hash_file(model_path) if model_path and os.path.exists(model_path) else None,
            "train_data_hash": _hash_file(train_data_path) if train_data_path and os.path.exists(train_data_path) else None,
        },
        "dataset": {
            "n_rows": int(X_train.shape[0]),
            "n_features": int(X_train.shape[1]),
            "feature_names": list(feature_names),
            "X_hash": _hash_array(X_train),
            "y_hash": _hash_array(y_train),
            "y_min": float(np.nanmin(y_train)) if y_train.size else None,
            "y_max": float(np.nanmax(y_train)) if y_train.size else None,
            "y_mean": float(np.nanmean(y_train)) if y_train.size else None,
            "y_std": float(np.nanstd(y_train)) if y_train.size else None,
        },
        "feature_ranges": {
            name: {
                "min": float(np.nanmin(X_train[:, i])) if X_train.size else None,
                "max": float(np.nanmax(X_train[:, i])) if X_train.size else None,
                "mean": float(np.nanmean(X_train[:, i])) if X_train.size else None,
            }
            for i, name in enumerate(feature_names)
        },
        "metrics": metrics or {},
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown",
        },
    }

    if extra:
        manifest["extra"] = extra

    return manifest


# ─────────────────────────────────────────────────────────────
# Save / load
# ─────────────────────────────────────────────────────────────
def save_manifest(manifest: dict, directory="models", filename="manifest.json"):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=False)
    return path


def load_manifest(directory="models", filename="manifest.json"):
    path = os.path.join(directory, filename)
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────
# Human-readable summary
# ─────────────────────────────────────────────────────────────
def manifest_summary(manifest: dict) -> dict:
    """
    Return a compact dict for display in the PDF or UI.

    Only the fields a reader needs to reproduce the analysis.
    """
    if manifest is None:
        return {}

    m = manifest.get("model", {})
    d = manifest.get("dataset", {})
    metrics = manifest.get("metrics", {})
    env = manifest.get("environment", {})

    return {
        "Manifest version": manifest.get("manifest_version", "—"),
        "Generated at": manifest.get("generated_at", "—"),
        "Model hash": m.get("model_hash") or "—",
        "Training data hash": m.get("train_data_hash") or "—",
        "Dataset X hash": d.get("X_hash", "—"),
        "Dataset y hash": d.get("y_hash", "—"),
        "Training rows": d.get("n_rows", "—"),
        "Features": ", ".join(d.get("feature_names", [])),
        "Target transform": "log10" if m.get("use_log_target") else "none",
        "Residual std": f"{m.get('residual_std', 0):.4f}",
        "R² (held-out)": f"{metrics['r2']:.4f}" if "r2" in metrics else "—",
        "RMSE (held-out)": f"{metrics['rmse']:.4f}" if "rmse" in metrics else "—",
        "MAE (held-out)": f"{metrics['mae']:.4f}" if "mae" in metrics else "—",
        "Bias (held-out)": f"{metrics['bias']:+.4f}" if "bias" in metrics else "—",
        "Python": env.get("python", "—"),
        "Platform": env.get("platform", "—"),
    }


# ─────────────────────────────────────────────────────────────
# Feature-range check (for out-of-domain warnings)
# ─────────────────────────────────────────────────────────────
def check_feature_ranges(inputs: dict, manifest: dict) -> list:
    """
    Compare an input dict against the manifest's feature_ranges.

    Returns a list of dicts for any feature whose value falls outside
    [min, max] (±5% margin).
    """
    if manifest is None:
        return []
    ranges = manifest.get("feature_ranges", {})
    flags = []
    for k, v in inputs.items():
        if v is None or k not in ranges:
            continue
        rng = ranges[k]
        lo = rng.get("min")
        hi = rng.get("max")
        if lo is None or hi is None:
            continue
        span = hi - lo
        margin = 0.05 * span if span > 0 else 0.0
        if v < lo - margin:
            flags.append({
                "feature": k,
                "value": float(v),
                "train_min": float(lo),
                "train_max": float(hi),
                "direction": "below",
            })
        elif v > hi + margin:
            flags.append({
                "feature": k,
                "value": float(v),
                "train_min": float(lo),
                "train_max": float(hi),
                "direction": "above",
            })
    return flags