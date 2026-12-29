import numpy as np
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def _metrics_from_pred(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if y_true.size == 0:
        return {"r2": float("nan"), "rmse": float("nan"),
                "mae": float("nan"), "bias": float("nan"), "n": 0}
    resid = y_pred - y_true
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {
        "r2": float(r2),
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "mae": float(np.mean(np.abs(resid))),
        "bias": float(np.mean(resid)),
        "n": int(y_true.size),
    }


# ─────────────────────────────────────────────────────────────
# K-fold cross-validation (simple)
# ─────────────────────────────────────────────────────────────
def kfold_cv(
    X,
    y,
    model_factory,
    n_splits=5,
    shuffle=True,
    random_state=42,
    confidence=0.95,
):
    """
    Run K-fold cross-validation with fixed hyperparameters.

    Parameters
    ----------
    X, y : ndarray
    model_factory : callable
        Zero-argument callable that returns a fresh unfitted EnsembleModel.
    n_splits : int
    shuffle : bool
    random_state : int
    confidence : float
        Nominal PI level for coverage calculation.

    Returns
    -------
    dict with keys: n_splits, shuffle, random_state, confidence, folds,
                    oof_true, oof_pred, oof_lo, oof_hi, summary, oof_metrics
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = X.shape[0]

    if n_splits < 2:
        raise ValueError("n_splits must be >= 2.")
    if n_splits > n:
        raise ValueError(f"n_splits={n_splits} > n_samples={n}.")

    kf = KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)

    oof_pred = np.full(n, np.nan)
    oof_lo = np.full(n, np.nan)
    oof_hi = np.full(n, np.nan)
    folds = []

    for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(X), start=1):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        model = model_factory()
        model.fit(X_tr, y_tr)

        pred, lo, hi = model.predict_with_pi(X_va, confidence=confidence)

        oof_pred[va_idx] = pred
        oof_lo[va_idx] = lo
        oof_hi[va_idx] = hi

        m = _metrics_from_pred(y_va, pred)
        cov = float(np.mean((y_va >= lo) & (y_va <= hi)))
        width = float(np.mean(hi - lo))

        folds.append({
            "fold": fold_idx,
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
            "r2": m["r2"],
            "rmse": m["rmse"],
            "mae": m["mae"],
            "bias": m["bias"],
            "coverage": cov,
            "mean_width": width,
        })

    def _agg(key):
        vals = [f[key] for f in folds if np.isfinite(f[key])]
        if not vals:
            return {"mean": float("nan"), "std": float("nan")}
        return {"mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1))}

    summary = {
        "r2": _agg("r2"),
        "rmse": _agg("rmse"),
        "mae": _agg("mae"),
        "bias": _agg("bias"),
        "coverage": _agg("coverage"),
        "mean_width": _agg("mean_width"),
    }

    valid = np.isfinite(oof_pred) & np.isfinite(y)
    oof_metrics = _metrics_from_pred(y[valid], oof_pred[valid])
    oof_metrics["coverage"] = float(
        np.mean((y[valid] >= oof_lo[valid]) & (y[valid] <= oof_hi[valid]))
    )
    oof_metrics["mean_width"] = float(np.mean(oof_hi[valid] - oof_lo[valid]))

    return {
        "n_splits": n_splits,
        "shuffle": shuffle,
        "random_state": random_state,
        "confidence": confidence,
        "folds": folds,
        "oof_true": y,
        "oof_pred": oof_pred,
        "oof_lo": oof_lo,
        "oof_hi": oof_hi,
        "summary": summary,
        "oof_metrics": oof_metrics,
    }


def cv_to_manifest(cv_result):
    """Convert a kfold_cv result to a JSON-serializable dict for the manifest."""
    return {
        "n_splits": cv_result["n_splits"],
        "shuffle": cv_result["shuffle"],
        "random_state": cv_result["random_state"],
        "confidence": cv_result["confidence"],
        "folds": cv_result["folds"],
        "summary": cv_result["summary"],
        "oof_metrics": cv_result["oof_metrics"],
    }


# ─────────────────────────────────────────────────────────────
# Nested cross-validation (outer eval + inner hyperparameter search)
# ─────────────────────────────────────────────────────────────
def nested_cv(
    X,
    y,
    model_factory,
    param_grid,
    n_outer=5,
    n_inner=3,
    shuffle=True,
    random_state=42,
    confidence=0.95,
    scoring="neg_root_mean_squared_error",
    verbose=False,
):
    """
    Nested cross-validation: outer loop for evaluation, inner loop for
    hyperparameter selection.

    Parameters
    ----------
    X, y : ndarray
    model_factory : callable
        Zero-argument callable returning a fresh unfitted EnsembleModel.
    param_grid : dict
        Grid of hyperparameters to search in the inner loop.
        Keys are attribute paths on the model, e.g.:
          {"xgb__max_depth": [4, 6, 8], "lgbm__n_estimators": [200, 300]}
    n_outer, n_inner : int
    shuffle : bool
    random_state : int
    confidence : float
    scoring : str
        sklearn scoring string for the inner GridSearchCV.
    verbose : bool

    Returns
    -------
    dict with keys: n_outer, n_inner, shuffle, random_state, confidence,
                    scoring, param_grid, outer_folds, oof_true, oof_pred,
                    oof_lo, oof_hi, summary, oof_metrics
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = X.shape[0]

    if n_outer < 2:
        raise ValueError("n_outer must be >= 2.")
    if n_inner < 2:
        raise ValueError("n_inner must be >= 2.")
    if n_outer > n:
        raise ValueError(f"n_outer={n_outer} > n_samples={n}.")

    outer_kf = KFold(n_splits=n_outer, shuffle=shuffle,
                     random_state=random_state)

    oof_pred = np.full(n, np.nan)
    oof_lo = np.full(n, np.nan)
    oof_hi = np.full(n, np.nan)
    outer_folds = []

    for fold_idx, (tr_idx, va_idx) in enumerate(outer_kf.split(X), start=1):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        inner_kf = KFold(
            n_splits=n_inner,
            shuffle=shuffle,
            random_state=random_state + fold_idx,
        )

        base = model_factory()
        try:
            gs = GridSearchCV(
                estimator=base,
                param_grid=param_grid,
                cv=inner_kf,
                scoring=scoring,
                n_jobs=-1,
                verbose=1 if verbose else 0,
                refit=True,
            )
            gs.fit(X_tr, y_tr)
            best_params = gs.best_params_
            best_inner_score = float(gs.best_score_)
            model = gs.best_estimator_
        except Exception as e:
            if verbose:
                print(f"  [fold {fold_idx}] GridSearch failed ({e}); "
                      "falling back to default params.")
            best_params = {}
            best_inner_score = float("nan")
            model = base
            model.fit(X_tr, y_tr)

        pred, lo, hi = model.predict_with_pi(X_va, confidence=confidence)

        oof_pred[va_idx] = pred
        oof_lo[va_idx] = lo
        oof_hi[va_idx] = hi

        m = _metrics_from_pred(y_va, pred)
        cov = float(np.mean((y_va >= lo) & (y_va <= hi)))
        width = float(np.mean(hi - lo))

        outer_folds.append({
            "fold": fold_idx,
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
            "best_params": best_params,
            "best_inner_score": best_inner_score,
            "r2": m["r2"],
            "rmse": m["rmse"],
            "mae": m["mae"],
            "bias": m["bias"],
            "coverage": cov,
            "mean_width": width,
        })

        if verbose:
            print(f"  [outer fold {fold_idx}/{n_outer}] "
                  f"R²={m['r2']:.3f} RMSE={m['rmse']:.4f} "
                  f"best_params={best_params}")

    def _agg(key):
        vals = [f[key] for f in outer_folds if np.isfinite(f[key])]
        if not vals:
            return {"mean": float("nan"), "std": float("nan")}
        return {"mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1))}

    summary = {
        "r2": _agg("r2"),
        "rmse": _agg("rmse"),
        "mae": _agg("mae"),
        "bias": _agg("bias"),
        "coverage": _agg("coverage"),
        "mean_width": _agg("mean_width"),
    }

    valid = np.isfinite(oof_pred) & np.isfinite(y)
    oof_metrics = _metrics_from_pred(y[valid], oof_pred[valid])
    oof_metrics["coverage"] = float(
        np.mean((y[valid] >= oof_lo[valid]) & (y[valid] <= oof_hi[valid]))
    )
    oof_metrics["mean_width"] = float(np.mean(oof_hi[valid] - oof_lo[valid]))

    return {
        "n_outer": n_outer,
        "n_inner": n_inner,
        "shuffle": shuffle,
        "random_state": random_state,
        "confidence": confidence,
        "scoring": scoring,
        "param_grid": param_grid,
        "outer_folds": outer_folds,
        "oof_true": y,
        "oof_pred": oof_pred,
        "oof_lo": oof_lo,
        "oof_hi": oof_hi,
        "summary": summary,
        "oof_metrics": oof_metrics,
    }


def nested_cv_to_manifest(nested_result):
    """Convert a nested_cv result to a JSON-serializable dict for the manifest."""
    return {
        "n_outer": nested_result["n_outer"],
        "n_inner": nested_result["n_inner"],
        "shuffle": nested_result["shuffle"],
        "random_state": nested_result["random_state"],
        "confidence": nested_result["confidence"],
        "scoring": nested_result["scoring"],
        "param_grid": nested_result["param_grid"],
        "outer_folds": nested_result["outer_folds"],
        "summary": nested_result["summary"],
        "oof_metrics": nested_result["oof_metrics"],
    }