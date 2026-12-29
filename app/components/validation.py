import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
for p in (SRC_DIR, PROJECT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

FEATURE_ORDER = ["sand", "silt", "clay", "bd", "om", "ph", "ec", "wc"]


# ─────────────────────────────────────────────────────────────
# Manifest loaders
# ─────────────────────────────────────────────────────────────
def _load_cv_from_manifest(models_dir):
    """Load K-fold CV results from the manifest, if present."""
    try:
        from soil_hydraulics.manifest import load_manifest
        m = load_manifest(models_dir)
        if m is None:
            return None
        extra = m.get("extra", {}) or {}
        return extra.get("cv")
    except Exception:
        return None


def _load_nested_cv_from_manifest(models_dir):
    """Load nested-CV results from the manifest, if present."""
    try:
        from soil_hydraulics.manifest import load_manifest
        m = load_manifest(models_dir)
        if m is None:
            return None
        extra = m.get("extra", {}) or {}
        return extra.get("nested_cv")
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────
def _metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    n = y_true.size
    if n == 0:
        return {"n": 0, "r2": float("nan"), "rmse": float("nan"),
                "mae": float("nan"), "bias": float("nan"),
                "mape": float("nan")}
    resid = y_pred - y_true
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    mae = float(np.mean(np.abs(resid)))
    bias = float(np.mean(resid))
    with np.errstate(divide="ignore", invalid="ignore"):
        mape = float(np.mean(np.abs(resid) / np.abs(y_true)) * 100.0)
        if not np.isfinite(mape):
            mape = float("nan")
    return {"n": int(n), "r2": r2, "rmse": rmse, "mae": mae,
            "bias": bias, "mape": mape}


def _metrics_log(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & (y_true > 0) & (y_pred > 0)
    if mask.sum() == 0:
        return _metrics(y_true, y_pred)
    return _metrics(np.log10(y_true[mask]), np.log10(y_pred[mask]))


# ─────────────────────────────────────────────────────────────
# Parity plot
# ─────────────────────────────────────────────────────────────
def _make_parity_fig(y_true, y_pred, use_log, lo=None, hi=None, title="Parity"):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if y_true.size == 0:
        return None

    log_axes = bool(use_log)
    if log_axes:
        pos = (y_true > 0) & (y_pred > 0)
        y_true = y_true[pos]
        y_pred = y_pred[pos]
        if y_true.size == 0:
            return None

    lo_v = float(min(y_true.min(), y_pred.min()))
    hi_v = float(max(y_true.max(), y_pred.max()))
    span = hi_v - lo_v if hi_v > lo_v else 1.0
    pad = 0.08 * span
    lo_v = lo_v - pad
    hi_v = hi_v + pad
    if lo_v <= 0:
        lo_v = max(1e-6, lo_v)

    line_x = np.array([lo_v, hi_v])
    line_y = line_x

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=line_x, y=line_y, mode="lines",
        line=dict(color="#333333", width=1.6, dash="dash"),
        name="1:1",
    ))

    if not log_axes:
        fig.add_trace(go.Scatter(
            x=line_x, y=line_x * 1.2, mode="lines",
            line=dict(color="rgba(46,134,171,0.35)", width=1),
            showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=line_x, y=line_x * 0.8, mode="lines",
            fill="tonexty",
            fillcolor="rgba(46,134,171,0.10)",
            line=dict(color="rgba(46,134,171,0.35)", width=1),
            name="±20% band",
        ))

    fig.add_trace(go.Scatter(
        x=y_true, y=y_pred, mode="markers",
        marker=dict(size=6, color="#2E86AB", opacity=0.65,
                    line=dict(width=0.5, color="white")),
        name=f"n = {y_true.size}",
    ))

    ax_kw = dict(
        title_text="Observed Ksat (cm/h)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.06)",
    )
    ay_kw = dict(
        title_text="Predicted Ksat (cm/h)",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.06)",
    )
    if log_axes:
        ax_kw["type"] = "log"
        ay_kw["type"] = "log"
    else:
        ax_kw["range"] = [lo_v, hi_v]
        ay_kw["range"] = [lo_v, hi_v]

    fig.update_xaxes(**ax_kw)
    fig.update_yaxes(**ay_kw)
    fig.update_layout(
        title=title,
        height=420,
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(font=dict(size=9)),
    )
    return fig


# ─────────────────────────────────────────────────────────────
# Residual plot
# ─────────────────────────────────────────────────────────────
def _make_residual_fig(y_true, y_pred, use_log):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if y_true.size == 0:
        return None

    if use_log:
        pos = (y_true > 0) & (y_pred > 0)
        if pos.sum() == 0:
            return None
        y_true = y_true[pos]
        y_pred = y_pred[pos]
        resid = np.log10(y_pred) - np.log10(y_true)
        ylabel = "log10(Pred) − log10(Obs)"
    else:
        resid = y_pred - y_true
        ylabel = "Pred − Obs (cm/h)"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_pred, y=resid, mode="markers",
        marker=dict(size=6, color="#A23B72", opacity=0.6,
                    line=dict(width=0.5, color="white")),
        name="Residuals",
    ))
    fig.add_trace(go.Scatter(
        x=[float(min(y_pred.min(), y_true.min())),
           float(max(y_pred.max(), y_true.max()))],
        y=[0, 0], mode="lines",
        line=dict(color="#333333", width=1.4, dash="dash"),
        name="Zero bias",
    ))
    fig.update_xaxes(title_text="Predicted Ksat (cm/h)",
                     type="log" if use_log else "linear")
    fig.update_yaxes(title_text=ylabel)
    fig.update_layout(
        title="Residuals vs. Predicted",
        height=360,
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(font=dict(size=9)),
    )
    return fig


# ─────────────────────────────────────────────────────────────
# Metric cards
# ─────────────────────────────────────────────────────────────
def _metric_cards(m, use_log, n_label="samples"):
    r2 = m["r2"]
    st.markdown("##### Accuracy Metrics")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("R²", f"{r2:.4f}" if np.isfinite(r2) else "—")
    unit = "log10" if use_log else "cm/h"
    c2.metric("RMSE", f"{m['rmse']:.4f}" if np.isfinite(m['rmse']) else "—",
              help=f"Root mean squared error ({unit})")
    c3.metric("MAE", f"{m['mae']:.4f}" if np.isfinite(m['mae']) else "—",
              help=f"Mean absolute error ({unit})")
    c4.metric("Bias", f"{m['bias']:+.4f}" if np.isfinite(m['bias']) else "—",
              help="Mean(pred − obs). Positive = over-prediction.")
    c5.metric("N", f"{m['n']}")


# ─────────────────────────────────────────────────────────────
# Main renderer
# ─────────────────────────────────────────────────────────────
def render_validation_section(model_full, X_train, y_train, use_log=False):
    """
    Render the Model Validation section.

    Parameters
    ----------
    model_full : EnsembleModel
    X_train, y_train : ndarray or None
    use_log : bool
    """
    st.subheader("✅ Model Validation")

    if X_train is None or y_train is None:
        st.warning(
            "Training data not available in `models/train_data.npz`. "
            "Re-run `python train_data.py`."
        )
        return

    # ── Determine what to evaluate ───────────────────────────
    st.markdown("#### Evaluation Set")
    eval_choice = st.radio(
        "Which predictions should the parity plot use?",
        options=[
            "Held-out validation split (from training)",
            "Full training set (in-sample, optimistic)",
            "Upload a CSV of (features..., ksat) for external validation",
        ],
        index=0,
        horizontal=False,
        key="val_eval_choice",
    )

    X_eval = y_eval = y_pred = None
    dataset_label = ""

    if eval_choice.startswith("Held-out"):
        from sklearn.model_selection import train_test_split
        try:
            _, X_val, _, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42
            )
            X_eval, y_eval = X_val, y_val
            y_pred = model_full.predict(X_eval)
            dataset_label = f"held-out validation split (n={len(y_eval)})"
        except Exception as e:
            st.error(f"Could not recreate validation split: {e}")
            return

    elif eval_choice.startswith("Full training"):
        X_eval, y_eval = X_train, y_train
        y_pred = model_full.predict(X_eval)
        dataset_label = f"full training set (n={len(y_eval)}, in-sample)"

    else:
        uploaded = st.file_uploader(
            "Upload CSV with feature columns + `ksat` column",
            type=["csv"],
            key="val_upload",
        )
        if uploaded is None:
            st.info(
                "Upload a CSV with the same feature columns used in training "
                f"({', '.join(FEATURE_ORDER)}) plus a `ksat` column."
            )
            return
        try:
            df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            return

        if "ksat" not in df.columns:
            st.error("CSV must contain a `ksat` column.")
            return

        missing = [c for c in FEATURE_ORDER if c not in df.columns]
        if missing:
            st.error(f"CSV is missing columns: {missing}")
            return

        X_eval = df[FEATURE_ORDER].to_numpy(dtype=float)
        y_eval = df["ksat"].to_numpy(dtype=float)
        ok = np.isfinite(X_eval).all(axis=1) & np.isfinite(y_eval)
        X_eval, y_eval = X_eval[ok], y_eval[ok]
        if X_eval.shape[0] == 0:
            st.error("No valid rows after dropping non-finite values.")
            return
        y_pred = model_full.predict(X_eval)
        dataset_label = f"uploaded external set (n={len(y_eval)})"

    st.caption(f"Evaluated on **{dataset_label}**.")

    # ── Metrics ─────────────────────────────────────────────
    m = _metrics(y_eval, y_pred)
    _metric_cards(m, use_log)

    if use_log:
        m_log = _metrics_log(y_eval, y_pred)
        st.caption(
            f"Log10-space: R² = **{m_log['r2']:.4f}**, "
            f"RMSE = **{m_log['rmse']:.4f}**, "
            f"MAE = **{m_log['mae']:.4f}**, "
            f"Bias = **{m_log['bias']:+.4f}**"
        )

    # ── Parity plot ─────────────────────────────────────────
    st.markdown("#### Parity Plot")
    st.caption(
        "Points close to the dashed 1:1 line are well predicted. "
        "Points far from it are where the model struggles."
        + ("" if use_log else " The shaded band is ±20%.")
    )
    parity_fig = _make_parity_fig(y_eval, y_pred, use_log)
    if parity_fig is not None:
        st.plotly_chart(parity_fig, use_container_width=True)
    else:
        st.info("No finite points to plot.")

    # ── Residual plot ───────────────────────────────────────
    st.markdown("#### Residual Diagnostics")
    resid_fig = _make_residual_fig(y_eval, y_pred, use_log)
    if resid_fig is not None:
        st.plotly_chart(resid_fig, use_container_width=True)
    else:
        st.info("No finite points to plot.")

    # ── K-fold CV table ─────────────────────────────────────
    models_dir = os.path.join(PROJECT_ROOT, "models")
    cv_data = _load_cv_from_manifest(models_dir)
    if cv_data is not None:
        st.markdown(f"#### K-Fold Cross-Validation ({cv_data.get('n_splits', '?')} folds)")
        st.caption(
            "Per-fold metrics on the full training set. The OOF row is the "
            "pooled out-of-fold estimate — the most honest single number."
        )
        fold_rows = []
        for f in cv_data.get("folds", []):
            fold_rows.append({
                "Fold": f.get("fold", "—"),
                "N train": f.get("n_train", "—"),
                "N val": f.get("n_val", "—"),
                "R²": f"{f['r2']:.4f}" if f.get("r2") is not None else "—",
                "RMSE": f"{f['rmse']:.4f}" if f.get("rmse") is not None else "—",
                "MAE": f"{f['mae']:.4f}" if f.get("mae") is not None else "—",
                "Bias": f"{f['bias']:+.4f}" if f.get("bias") is not None else "—",
                "Cov95": f"{f['coverage']*100:.1f}%" if f.get("coverage") is not None else "—",
            })
        st.dataframe(pd.DataFrame(fold_rows), use_container_width=True, hide_index=True)

        om = cv_data.get("oof_metrics")
        if om:
            st.markdown("##### Pooled Out-of-Fold Metrics")
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("OOF R²", f"{om.get('r2', float('nan')):.4f}")
            c2.metric("OOF RMSE", f"{om.get('rmse', float('nan')):.4f}")
            c3.metric("OOF MAE", f"{om.get('mae', float('nan')):.4f}")
            c4.metric("OOF Bias", f"{om.get('bias', float('nan')):+.4f}")
            c5.metric("OOF Cov95", f"{om.get('coverage', float('nan'))*100:.1f}%")

    # ── Nested CV table ─────────────────────────────────────
    nested_data = _load_nested_cv_from_manifest(models_dir)
    if nested_data is not None:
        n_outer = nested_data.get("n_outer", "?")
        n_inner = nested_data.get("n_inner", "?")
        st.markdown(
            f"#### Nested Cross-Validation "
            f"({n_outer} outer × {n_inner} inner folds)"
        )
        st.caption(
            "Inner loop selects hyperparameters; outer loop evaluates. "
            "The OOF row is the unbiased estimate of generalization when "
            "hyperparameters are tuned."
        )
        nested_rows = []
        for f in nested_data.get("outer_folds", []):
            bp = f.get("best_params") or {}
            bp_str = ", ".join(f"{k}={v}" for k, v in bp.items()) or "—"
            nested_rows.append({
                "Fold": f.get("fold", "—"),
                "N train": f.get("n_train", "—"),
                "N val": f.get("n_val", "—"),
                "R²": f"{f['r2']:.4f}" if f.get("r2") is not None else "—",
                "RMSE": f"{f['rmse']:.4f}" if f.get("rmse") is not None else "—",
                "MAE": f"{f['mae']:.4f}" if f.get("mae") is not None else "—",
                "Cov95": f"{f['coverage']*100:.1f}%" if f.get("coverage") is not None else "—",
                "Best params": bp_str,
            })
        st.dataframe(
            pd.DataFrame(nested_rows),
            use_container_width=True,
            hide_index=True,
        )

        nom = nested_data.get("oof_metrics")
        if nom:
            st.markdown("##### Pooled Out-of-Fold Metrics (Nested)")
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Nested OOF R²", f"{nom.get('r2', float('nan')):.4f}")
            c2.metric("Nested OOF RMSE", f"{nom.get('rmse', float('nan')):.4f}")
            c3.metric("Nested OOF MAE", f"{nom.get('mae', float('nan')):.4f}")
            c4.metric("Nested OOF Bias", f"{nom.get('bias', float('nan')):+.4f}")
            c5.metric(
                "Nested OOF Cov95",
                f"{nom.get('coverage', float('nan'))*100:.1f}%",
            )

    # ── Per-texture breakdown ───────────────────────────────
    st.markdown("#### Performance by Texture Class")
    st.caption(
        "USDA texture classes derived from sand/silt/clay. Useful for "
        "spotting where the model is weak."
    )
    tex_df = _texture_breakdown(X_eval, y_eval, y_pred, use_log)
    if tex_df is not None and not tex_df.empty:
        st.dataframe(tex_df, use_container_width=True, hide_index=True)
    else:
        st.caption("Texture columns not available in the evaluation set.")

    # ── Downloadable evaluation table ───────────────────────
    eval_df = pd.DataFrame(X_eval, columns=FEATURE_ORDER)
    eval_df["ksat_observed"] = y_eval
    eval_df["ksat_predicted"] = y_pred
    eval_df["residual"] = y_pred - y_eval
    if use_log:
        with np.errstate(divide="ignore", invalid="ignore"):
            eval_df["log10_observed"] = np.log10(y_eval)
            eval_df["log10_predicted"] = np.log10(y_pred)

    csv_bytes = eval_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Evaluation Table (CSV)",
        data=csv_bytes,
        file_name="model_validation_eval.csv",
        mime="text/csv",
    )

    # ── Version comparison ─────────────────────────────────
    _render_version_comparison()

    # ── Caveat ─────────────────────────────────────────────
    st.info(
        "**Note.** Metrics on the held-out validation split are an honest "
        "estimate of generalization *within the training distribution*. "
        "Metrics on the full training set are optimistic (in-sample). "
        "For a truly independent check, upload an external dataset that was "
        "not used during training."
    )


# ─────────────────────────────────────────────────────────────
# Version comparison
# ─────────────────────────────────────────────────────────────
def _render_version_comparison():
    """Show a comparison table across registered model versions."""
    try:
        from soil_hydraulics.registry import list_versions, compare_versions
    except Exception:
        return
    models_dir = os.path.join(PROJECT_ROOT, "models")
    versions = list_versions(models_dir)
    if len(versions) < 2:
        return

    st.markdown("#### Version Comparison")
    st.caption(
        "Pick two registered versions to compare their recorded metrics. "
        "Δ = right − left."
    )
    opts = [v["version_id"] for v in versions]
    c1, c2 = st.columns(2)
    with c1:
        left = st.selectbox("Left", opts, index=0, key="cmp_left")
    with c2:
        right = st.selectbox("Right", opts, index=len(opts) - 1, key="cmp_right")

    if left == right:
        st.info("Select two different versions.")
        return

    cmp = compare_versions(left, right, models_dir)
    rows = []
    for k, (v1, v2, delta) in cmp.items():
        def _fmt(v):
            if v is None:
                return "—"
            if isinstance(v, float):
                return f"{v:.4f}"
            return str(v)
        d = "—" if delta is None else f"{delta:+.4f}"
        rows.append({"Metric": k, "Left": _fmt(v1), "Right": _fmt(v2), "Δ": d})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────
# USDA texture classification (lightweight)
# ─────────────────────────────────────────────────────────────
def _usda_texture(sand, silt, clay):
    s, si, c = float(sand), float(silt), float(clay)
    if c >= 40 and si < 40 and s < 45:
        return "Clay"
    if c >= 35 and s >= 45:
        return "Sandy clay"
    if c >= 35 and si >= 40:
        return "Silty clay"
    if 27 <= c < 40 and 20 <= s <= 45:
        return "Clay loam"
    if 20 <= c < 35 and s < 20 and si >= 40:
        return "Silty clay loam"
    if 20 <= c < 35 and s >= 45:
        return "Sandy clay loam"
    if c < 20 and si >= 80:
        return "Silt"
    if c < 27 and 50 <= si < 80:
        return "Silt loam"
    if c < 20 and 20 <= si < 50 and s >= 45:
        return "Loam"
    if c < 15 and si < 30 and s >= 70:
        return "Sand"
    if c < 15 and si < 30 and 50 <= s < 70:
        return "Sandy loam"
    if c < 15 and si < 50 and 43 <= s < 85:
        return "Loamy sand"
    return "Other"


def _texture_breakdown(X_eval, y_eval, y_pred, use_log):
    if X_eval is None or X_eval.shape[0] == 0:
        return None
    cols = {name: X_eval[:, FEATURE_ORDER.index(name)] for name in ("sand", "silt", "clay")}
    labels = [_usda_texture(cols["sand"][i], cols["silt"][i], cols["clay"][i])
              for i in range(X_eval.shape[0])]

    rows = []
    for cls in sorted(set(labels)):
        idx = [i for i, l in enumerate(labels) if l == cls]
        if not idx:
            continue
        m = _metrics(y_eval[idx], y_pred[idx])
        rows.append({
            "Texture class": cls,
            "N": m["n"],
            "R²": f"{m['r2']:.4f}" if np.isfinite(m['r2']) else "—",
            "RMSE": f"{m['rmse']:.4f}" if np.isfinite(m['rmse']) else "—",
            "MAE": f"{m['mae']:.4f}" if np.isfinite(m['mae']) else "—",
            "Bias": f"{m['bias']:+.4f}" if np.isfinite(m['bias']) else "—",
        })
    return pd.DataFrame(rows)