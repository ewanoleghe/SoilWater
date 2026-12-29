"""
SoilHydraPredict FastAPI service.

Run with:
    uvicorn api.main:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health                  (open — load balancer checks)
    GET  /versions                (admin key)
    GET  /manifest?version=...    (any key)
    POST /predict                 (any key)
    POST /predict/batch           (any key)

Auth:
    X-API-Key: shp_...  OR  Authorization: Bearer shp_...
    Dev bypass: set env SOILHYDRA_API_KEY=<raw>
"""

import os
import sys
from functools import lru_cache

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
for p in (SRC_DIR, PROJECT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Depends
from fastapi.responses import JSONResponse

from soil_hydraulics import EnsembleModel
from soil_hydraulics.api_schemas import (
    SoilFeatures,
    PredictRequest,
    PredictResponse,
    BatchPredictRequest,
    BatchPredictResponse,
    VersionsResponse,
    VersionInfo,
    HealthResponse,
)
from api.auth import require_api_key, require_admin_key

FEATURE_ORDER = ["sand", "silt", "clay", "bd", "om", "ph", "ec", "wc"]
MIN_ROWS = 20
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

app = FastAPI(
    title="SoilHydraPredict API",
    description=(
        "Programmatic access to the saturated hydraulic conductivity "
        "ensemble model. Supports the current model and registered "
        "version snapshots. Endpoints other than /health require an "
        "API key (X-API-Key header or Authorization: Bearer)."
    ),
    version="1.0.0",
)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def _ksat_class(ksat_cm_h: float):
    if ksat_cm_h < 0.01:
        return ("Very low", "🔴")
    if ksat_cm_h < 0.1:
        return ("Low", "🟠")
    if ksat_cm_h < 1.0:
        return ("Moderate", "🟡")
    if ksat_cm_h < 10.0:
        return ("High", "🟢")
    return ("Very high", "🟢")


def _load_current():
    model = EnsembleModel.load(MODELS_DIR)
    use_log = bool(getattr(model, "use_log_target", False))
    data_path = os.path.join(MODELS_DIR, "train_data.npz")
    if os.path.exists(data_path):
        td = np.load(data_path)
        X = td["X"]
        y = td["y"]
        mask = td["mask"] if "mask" in td.files else np.ones_like(X, dtype=bool)
        if "use_log_target" in td.files:
            use_log = bool(td["use_log_target"][0])
        return model, X, y, mask, use_log
    return model, None, None, None, use_log


@lru_cache(maxsize=8)
def _load_cached(version_id: str):
    if version_id == "__current__":
        return _load_current()
    from soil_hydraulics.registry import load_version_model
    model, td, use_log = load_version_model(version_id, MODELS_DIR)
    if td is not None:
        return model, td["X"], td["y"], td["mask"], use_log
    return model, None, None, None, use_log


@lru_cache(maxsize=8)
def _load_subset_model(version_id: str, active_keys: tuple):
    model_full, X_train, y_train, train_mask, use_log = _load_cached(version_id)
    if len(active_keys) == len(FEATURE_ORDER):
        return model_full
    if X_train is None or train_mask is None:
        raise RuntimeError(
            "Feature-subset refit requested but train_data.npz is missing "
            "for this version."
        )
    idx = [FEATURE_ORDER.index(k) for k in active_keys]
    rows_ok = train_mask[:, idx].all(axis=1)
    n_ok = int(rows_ok.sum())
    if n_ok < MIN_ROWS:
        raise RuntimeError(
            f"Not enough rows ({n_ok}) with all active features measured. "
            f"Need at least {MIN_ROWS}."
        )
    m = EnsembleModel(use_log_target=use_log).fit(
        X_train[rows_ok][:, idx], y_train[rows_ok]
    )
    return m


def _resolve_model(version_id, features: SoilFeatures):
    key_map = {"__current__": "Current", None: "Current"}
    v_str = version_id if version_id is not None else "__current__"
    v_display = key_map.get(v_str, v_str)

    try:
        model_full, X_train, y_train, train_mask, use_log = _load_cached(v_str)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")

    feat_dict = features.model_dump()
    active_keys = tuple(k for k in FEATURE_ORDER if feat_dict.get(k) is not None)
    if not active_keys:
        raise HTTPException(
            status_code=422,
            detail="At least one feature must be provided.",
        )

    try:
        model = _load_subset_model(v_str, active_keys)
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))

    model_hash = None
    pi_method = "unknown"
    try:
        if v_str == "__current__":
            from soil_hydraulics.manifest import load_manifest
            man = load_manifest(MODELS_DIR)
        else:
            from soil_hydraulics.registry import load_version_manifest
            man = load_version_manifest(v_str, MODELS_DIR)
        if man is not None:
            model_hash = (man.get("model") or {}).get("model_hash")
            extra = man.get("extra") or {}
            pi_method = extra.get("pi_method", "unknown")
    except Exception:
        pass

    return model, active_keys, {
        "version": v_display,
        "version_id": v_str,
        "use_log": use_log,
        "pi_method": pi_method,
        "model_hash": model_hash,
    }


def _predict_one(model, active_keys, feat_dict, confidence, meta):
    active_values = [feat_dict[k] for k in active_keys]
    X = np.array([active_values], dtype=float)
    pred, lo, hi = model.predict_with_pi(X, confidence=confidence)
    pred, lo, hi = float(pred[0]), float(lo[0]), float(hi[0])
    cls_label, cls_emoji = _ksat_class(pred)
    return PredictResponse(
        ksat_cm_h=pred,
        pi_lower_cm_h=lo,
        pi_upper_cm_h=hi,
        confidence=confidence,
        ksat_class=cls_label,
        ksat_class_emoji=cls_emoji,
        active_features=list(active_keys),
        version=meta["version"],
        pi_method=meta["pi_method"],
        model_hash=meta["model_hash"],
    )


# ─────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
def health():
    """Liveness + model availability check. No key required."""
    try:
        model, X, _, _, _ = _load_cached("__current__")
        loaded = True
        n_feat = len(getattr(model, "feature_names_in_", FEATURE_ORDER))
    except Exception:
        loaded = False
        n_feat = 0

    n_versions = 0
    try:
        from soil_hydraulics.registry import list_versions
        n_versions = len(list_versions(MODELS_DIR))
    except Exception:
        pass

    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        n_features_expected=n_feat,
        n_versions=n_versions,
    )


@app.get("/versions", response_model=VersionsResponse,
         dependencies=[Depends(require_admin_key)])
def versions():
    """List registered model versions + which one is active. Admin key required."""
    try:
        from soil_hydraulics.registry import load_registry
        reg = load_registry(MODELS_DIR)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    active = reg.get("active")
    out = []
    for v in reg.get("versions", []):
        m = v.get("metrics") or {}
        out.append(VersionInfo(
            version_id=v.get("version_id", ""),
            created_at=v.get("created_at", ""),
            label=v.get("label", ""),
            notes=v.get("notes", ""),
            r2=m.get("r2"),
            rmse=m.get("rmse"),
            cv_oof_r2=m.get("cv_oof_r2"),
            cv_n_splits=m.get("cv_n_splits"),
            active=(v.get("version_id") == active),
        ))
    return VersionsResponse(versions=out, active=active)


@app.get("/manifest", dependencies=[Depends(require_api_key)])
def manifest(version: str = Query(None, description="Version ID, or omit for current")):
    """Return the reproducibility manifest for a version (or current)."""
    try:
        if version is None or version == "__current__":
            from soil_hydraulics.manifest import load_manifest
            man = load_manifest(MODELS_DIR)
        else:
            from soil_hydraulics.registry import load_version_manifest
            man = load_version_manifest(version, MODELS_DIR)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    if man is None:
        raise HTTPException(
            status_code=404,
            detail=f"Manifest not found for version: {version or 'current'}",
        )
    return JSONResponse(content=man)


@app.post("/predict", response_model=PredictResponse,
          dependencies=[Depends(require_api_key)])
def predict(req: PredictRequest):
    """Predict Ksat for a single soil sample."""
    model, active_keys, meta = _resolve_model(req.version, req.features)
    feat_dict = req.features.model_dump()
    return _predict_one(model, active_keys, feat_dict, req.confidence, meta)


@app.post("/predict/batch", response_model=BatchPredictResponse,
          dependencies=[Depends(require_api_key)])
def predict_batch(req: BatchPredictRequest):
    """Predict Ksat for multiple samples. Each sample may have a different
    subset of features measured; the appropriate model is selected per sample."""
    if not req.samples:
        raise HTTPException(status_code=422, detail="Empty samples list.")

    results = []
    for i, feats in enumerate(req.samples):
        try:
            model, active_keys, meta = _resolve_model(req.version, feats)
            results.append(
                _predict_one(model, active_keys, feats.model_dump(), req.confidence, meta)
            )
        except HTTPException as e:
            raise HTTPException(
                status_code=e.status_code,
                detail=f"sample {i}: {e.detail}",
            )
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"sample {i}: {e}",
            )

    return BatchPredictResponse(predictions=results, n=len(results))


@app.get("/")
def root():
    return {
        "service": "SoilHydraPredict API",
        "docs": "/docs",
        "endpoints": [
            "/health  (open)",
            "/versions  (admin key)",
            "/manifest  (any key)",
            "/predict  (any key)",
            "/predict/batch  (any key)",
        ],
    }