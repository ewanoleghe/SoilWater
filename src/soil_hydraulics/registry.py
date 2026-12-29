import json
import os
import shutil
from datetime import datetime


REGISTRY_FILENAME = "registry.json"
VERSIONS_DIRNAME = "versions"


# ─────────────────────────────────────────────────────────────
# Registry index
# ─────────────────────────────────────────────────────────────
def _registry_path(models_dir="models"):
    return os.path.join(models_dir, REGISTRY_FILENAME)


def load_registry(models_dir="models"):
    """Return the registry dict, or an empty skeleton if missing."""
    path = _registry_path(models_dir)
    if not os.path.exists(path):
        return {"versions": [], "active": None}
    try:
        with open(path, "r") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {"versions": [], "active": None}
        data.setdefault("versions", [])
        data.setdefault("active", None)
        return data
    except Exception:
        return {"versions": [], "active": None}


def save_registry(registry, models_dir="models"):
    os.makedirs(models_dir, exist_ok=True)
    with open(_registry_path(models_dir), "w") as f:
        json.dump(registry, f, indent=2, sort_keys=False)


# ─────────────────────────────────────────────────────────────
# Version naming
# ─────────────────────────────────────────────────────────────
def _next_version_id(models_dir="models"):
    """Return a unique version ID like v20260115_142210."""
    base = "v" + datetime.now().strftime("%Y%m%d_%H%M%S")
    versions_root = os.path.join(models_dir, VERSIONS_DIRNAME)
    candidate = base
    n = 1
    while os.path.exists(os.path.join(versions_root, candidate)):
        n += 1
        candidate = f"{base}_{n}"
    return candidate


# ─────────────────────────────────────────────────────────────
# Save a version snapshot
# ─────────────────────────────────────────────────────────────
def register_version(
    models_dir="models",
    label=None,
    notes=None,
    copy_files=None,
    activate=True,
):
    """
    Snapshot the current model artifacts into a versioned folder and
    append to the registry index.

    Parameters
    ----------
    models_dir : str
        Root models directory (contains ensemble.pkl, manifest.json, etc.).
    label : str or None
        Human-readable label (e.g., "baseline", "with_om", "cv5_run").
    notes : str or None
        Free-text notes.
    copy_files : list[str] or None
        Filenames to copy from models_dir into the version folder.
        Default: ensemble.pkl, scaler.pkl, residual_std.pkl,
                 train_data.npz, manifest.json.
    activate : bool
        If True, mark this version as the active one.

    Returns
    -------
    dict describing the new version entry.
    """
    if copy_files is None:
        copy_files = [
            "ensemble.pkl",
            "scaler.pkl",
            "residual_std.pkl",
            "train_data.npz",
            "manifest.json",
        ]

    versions_root = os.path.join(models_dir, VERSIONS_DIRNAME)
    os.makedirs(versions_root, exist_ok=True)
    version_id = _next_version_id(models_dir)
    version_dir = os.path.join(versions_root, version_id)
    os.makedirs(version_dir, exist_ok=True)

    copied = []
    for fn in copy_files:
        src = os.path.join(models_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(version_dir, fn))
            copied.append(fn)

    # Extract summary metrics from manifest if present
    metrics_summary = {}
    manifest_path = os.path.join(version_dir, "manifest.json")
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r") as f:
                man = json.load(f)
            m = man.get("metrics", {}) or {}
            metrics_summary = {
                "r2": m.get("r2"),
                "rmse": m.get("rmse"),
                "mae": m.get("mae"),
                "bias": m.get("bias"),
                "coverage_95": m.get("coverage_95"),
                "n": m.get("n"),
                "cv_oof_r2": m.get("cv_oof_r2"),
                "cv_n_splits": m.get("cv_n_splits"),
            }
        except Exception:
            metrics_summary = {}

    entry = {
        "version_id": version_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "label": label or version_id,
        "notes": notes or "",
        "files": copied,
        "metrics": metrics_summary,
    }

    registry = load_registry(models_dir)
    registry["versions"].append(entry)
    if activate:
        registry["active"] = version_id
    save_registry(registry, models_dir)

    return entry


# ─────────────────────────────────────────────────────────────
# List / activate / load
# ─────────────────────────────────────────────────────────────
def list_versions(models_dir="models"):
    """Return the list of version entries, newest last."""
    reg = load_registry(models_dir)
    return reg.get("versions", [])


def get_active_version(models_dir="models"):
    """Return the active version entry (dict) or None."""
    reg = load_registry(models_dir)
    active = reg.get("active")
    if active is None:
        return None
    for v in reg.get("versions", []):
        if v.get("version_id") == active:
            return v
    return None


def set_active_version(version_id, models_dir="models"):
    """Mark a version as active. Returns the entry or None if not found."""
    reg = load_registry(models_dir)
    for v in reg.get("versions", []):
        if v.get("version_id") == version_id:
            reg["active"] = version_id
            save_registry(reg, models_dir)
            return v
    return None


def version_dir(version_id, models_dir="models"):
    return os.path.join(models_dir, VERSIONS_DIRNAME, version_id)


def load_version_manifest(version_id, models_dir="models"):
    path = os.path.join(version_dir(version_id, models_dir), "manifest.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def load_version_model(version_id, models_dir="models"):
    """
    Load the EnsembleModel for a specific version.
    Returns (model, train_data_dict_or_None, use_log_bool).
    """
    import sys

    # Ensure src is importable
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    src_dir = os.path.join(project_root, "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from soil_hydraulics.models import EnsembleModel

    vdir = version_dir(version_id, models_dir)
    if not os.path.isdir(vdir):
        raise FileNotFoundError(f"Version directory not found: {vdir}")

    model = EnsembleModel.load(vdir)
    use_log = bool(getattr(model, "use_log_target", False))

    data_path = os.path.join(vdir, "train_data.npz")
    if os.path.exists(data_path):
        import numpy as np
        td = np.load(data_path)
        X = td["X"]
        y = td["y"]
        mask = td["mask"] if "mask" in td.files else np.ones_like(X, dtype=bool)
        if "use_log_target" in td.files:
            use_log = bool(td["use_log_target"][0])
        return model, {"X": X, "y": y, "mask": mask}, use_log

    return model, None, use_log


# ─────────────────────────────────────────────────────────────
# Compare two versions
# ─────────────────────────────────────────────────────────────
def compare_versions(v1_id, v2_id, models_dir="models"):
    """
    Compare two versions on the metrics recorded in their manifests.
    Returns a dict of {metric: (v1_val, v2_val, delta)}.
    """
    def _get_metrics(vid):
        man = load_version_manifest(vid, models_dir)
        if man is None:
            return {}
        return man.get("metrics", {}) or {}

    m1 = _get_metrics(v1_id)
    m2 = _get_metrics(v2_id)

    keys = sorted(set(m1.keys()) | set(m2.keys()))
    out = {}
    for k in keys:
        v1 = m1.get(k)
        v2 = m2.get(k)
        delta = None
        if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
            delta = float(v2) - float(v1)
        out[k] = (v1, v2, delta)
    return out


def delete_version(version_id, models_dir="models", hard=False):
    """
    Remove a version from the registry.
    If hard=True, also delete the version directory.
    """
    reg = load_registry(models_dir)
    remaining = [v for v in reg.get("versions", [])
                 if v.get("version_id") != version_id]
    if len(remaining) == len(reg.get("versions", [])):
        return False
    reg["versions"] = remaining
    if reg.get("active") == version_id:
        reg["active"] = remaining[-1]["version_id"] if remaining else None
    save_registry(reg, models_dir)
    if hard:
        vdir = version_dir(version_id, models_dir)
        if os.path.isdir(vdir):
            shutil.rmtree(vdir, ignore_errors=True)
    return True