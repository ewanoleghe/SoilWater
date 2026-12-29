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

FEATURE_LABELS = {
    "sand": "Sand (%)",
    "silt": "Silt (%)",
    "clay": "Clay (%)",
    "bd": "Bulk Density (g/cm³)",
    "om": "Organic Matter (%)",
    "ph": "pH",
    "ec": "EC (dS/m)",
    "wc": "Water Content (%)",
}

FEATURE_UNITS = {
    "sand": "%",
    "silt": "%",
    "clay": "%",
    "bd": "g/cm³",
    "om": "%",
    "ph": "",
    "ec": "dS/m",
    "wc": "%",
}


# ─────────────────────────────────────────────────────────────
# Feature importance
# ─────────────────────────────────────────────────────────────
def _permutation_importance(model, X, y, n_repeats=10, random_state=42):
    """
    Model-agnostic permutation importance.
    Works for any object with .predict(X).
    Returns dict: feature_index -> (mean, std).
    """
    rng = np.random.default_rng(random_state)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    base_pred = model.predict(X)
    base_rmse = float(np.sqrt(np.mean((y - base_pred) ** 2)))

    n_features = X.shape[1]
    importances = np.zeros((n_features, n_repeats))

    for j in range(n_features):
        for r in range(n_repeats):
            X_perm = X.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            pred = model.predict(X_perm)
            rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
            importances[j, r] = rmse - base_rmse

    result = {}
    for j in range(n_features):
        result[j] = (float(np.mean(importances[j])), float(np.std(importances[j])))
    return result, base_rmse


def _native_tree_importance(model):
    """
    Try to pull native feature_importances_ from RF/XGB/LGBM inside
    the EnsembleModel. Returns dict idx -> importance or None.
    """
    try:
        # EnsembleModel has .rf, .xgb, .lgbm
        parts = []
        weights = getattr(model, "weights", None)
        for i, est_name in enumerate(("rf", "xgb", "lgbm")):
            est = getattr(model, est_name, None)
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
        s = combined.sum()
        if s > 0:
            combined = combined / s
        return {j: float(combined[j]) for j in range(len(combined))}
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────
# Partial dependence
# ─────────────────────────────────────────────────────────────
def _partial_dependence(model, X_ref, feature_idx, grid):
    """
    Classic PDP: average prediction over X_ref with feature j
    replaced by each value in grid.
    Returns array of shape (len(grid),).
    """
    X_ref = np.asarray(X_ref, dtype=float)
    grid = np.asarray(grid, dtype=float)
    n = X_ref.shape[0]
    out = np.empty(len(grid))
    for k, v in enumerate(grid):
        X_mod = X_ref.copy()
        X_mod[:, feature_idx] = v
        out[k] = float(np.mean(model.predict(X_mod)))
    return out


# ─────────────────────────────────────────────────────────────
# Out-of-domain check
# ─────────────────────────────────────────────────────────────
def _ood_flags(inputs, active_keys, X_train):
    """
    Return list of dicts describing features whose input value falls
    outside the training min/max (with a small margin).
    """
    if X_train is None:
        return []
    flags = []
    for k in active_keys:
        v = inputs.get(k)
        if v is None:
            continue
        j = FEATURE_ORDER.index(k)
        col = X_train[:, j]
        col = col[np.isfinite(col)]
        if col.size == 0:
            continue
        lo, hi = float(np.min(col)), float(np.max(col))
        span = hi - lo
        margin = 0.05 * span if span > 0 else 0.0
        if v < lo - margin:
            flags.append({
                "feature": k,
                "value": float(v),
                "train_min": lo,
                "train_max": hi,
                "direction": "below",
            })
        elif v > hi + margin:
            flags.append({
                "feature": k,
                "value": float(v),
                "train_min": lo,
                "train_max": hi,
                "direction": "above",
            })
    return flags


# ─────────────────────────────────────────────────────────────
# Plotly figures
# ─────────────────────────────────────────────────────────────
def _make_importance_fig(native_imp, perm_imp, active_keys):
    labels = []
    native_vals = []
    perm_vals = []
    perm_err = []

    for j, k in enumerate(active_keys):
        labels.append(FEATURE_LABELS.get(k, k))
        native_vals.append(native_imp.get(j, 0.0) if native_imp else 0.0)
        if perm_imp is not None and j in perm_imp:
            perm_vals.append(perm_imp[j][0])
            perm_err.append(perm_imp[j][1])
        else:
            perm_vals.append(0.0)
            perm_err.append(0.0)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Native Tree Importance", "Permutation Importance (ΔRMSE)"),
        horizontal_spacing=0.12,
    )

    fig.add_trace(
        go.Bar(
            x=native_vals, y=labels, orientation="h",
            marker=dict(color="#2E86AB"),
            name="Native",
            text=[f"{v:.3f}" for v in native_vals],
            textposition="outside",
        ),
        row=1, col=1,
    )

    fig.add_trace(
        go.Bar(
            x=perm_vals, y=labels, orientation="h",
            marker=dict(color="#A23B72"),
            error_x=dict(type="data", array=perm_err, visible=True),
            name="Permutation",
            text=[f"{v:.3f}" for v in perm_vals],
            textposition="outside",
        ),
        row=1, col=2,
    )

    fig.update_layout(
        height=360,
        margin=dict(l=10, r=20, t=50, b=20),
        showlegend=False,
    )
    fig.update_xaxes(title_text="Importance", row=1, col=1)
    fig.update_xaxes(title_text="ΔRMSE", row=1, col=2)
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_yaxes(autorange="reversed", row=1, col=2)
    return fig


def _make_pdp_fig(model, X_ref, active_keys, inputs):
    n = len(active_keys)
    if n == 0:
        return None

    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))

    fig = make_subplots(
        rows=nrows, cols=ncols,
        subplot_titles=[FEATURE_LABELS.get(k, k) for k in active_keys],
        horizontal_spacing=0.10,
        vertical_spacing=0.14,
    )

    for idx, k in enumerate(active_keys):
        j = FEATURE_ORDER.index(k)
        col = X_ref[:, j]
        col = col[np.isfinite(col)]
        if col.size == 0:
            continue

        lo, hi = float(np.min(col)), float(np.max(col))
        if hi <= lo:
            continue
        grid = np.linspace(lo, hi, 40)

        pd_vals = _partial_dependence(model, X_ref, j, grid)

        r = idx // ncols + 1
        c = idx % ncols + 1

        fig.add_trace(
            go.Scatter(
                x=grid, y=pd_vals,
                mode="lines",
                line=dict(color="#2E86AB", width=2.5),
                name=FEATURE_LABELS.get(k, k),
                showlegend=False,
            ),
            row=r, col=c,
        )

        # Current input value marker
        cur = inputs.get(k)
        if cur is not None:
            fig.add_trace(
                go.Scatter(
                    x=[cur], y=[float(np.interp(cur, grid, pd_vals))],
                    mode="markers",
                    marker=dict(color="#C73E1D", size=10, symbol="diamond"),
                    name="Current",
                    showlegend=False,
                ),
                row=r, col=c,
            )

        fig.update_xaxes(title_text=FEATURE_UNITS.get(k, ""), row=r, col=c)
        fig.update_yaxes(title_text="Predicted Ksat (cm/h)", row=r, col=c)

    fig.update_layout(
        height=300 * nrows,
        margin=dict(l=10, r=20, t=50, b=20),
    )
    return fig


def _make_sensitivity_table(model, X_ref, active_keys, inputs):
    """
    One-row-per-feature table: predicted Ksat at low / mid / high of the
    training range, plus the % change from low to high.
    """
    rows = []
    for k in active_keys:
        j = FEATURE_ORDER.index(k)
        col = X_ref[:, j]
        col = col[np.isfinite(col)]
        if col.size == 0:
            continue
        lo, hi = float(np.min(col)), float(np.max(col))
        mid = 0.5 * (lo + hi)

        def _predict_at(v):
            X_mod = X_ref.copy()
            X_mod[:, j] = v
            return float(np.mean(model.predict(X_mod)))

        p_lo = _predict_at(lo)
        p_mid = _predict_at(mid)
        p_hi = _predict_at(hi)
        change_pct = ((p_hi - p_lo) / max(abs(p_lo), 1e-9)) * 100.0
        rows.append({
            "Feature": FEATURE_LABELS.get(k, k),
            "Train Min": f"{lo:.3f}",
            "Train Max": f"{hi:.3f}",
            "Ksat @ Min": f"{p_lo:.3f}",
            "Ksat @ Mid": f"{p_mid:.3f}",
            "Ksat @ Max": f"{p_hi:.3f}",
            "Δ Low→High (%)": f"{change_pct:+.1f}%",
            "Current": f"{inputs.get(k):.3f}" if inputs.get(k) is not None else "—",
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# Main renderer
# ─────────────────────────────────────────────────────────────
def render_interpret_section(model, inputs, active_keys, use_log=False):
    """
    Render the Interpretability section.

    Parameters
    ----------
    model : EnsembleModel
        Fitted model (or feature-subset refit).
    inputs : dict
        Current sidebar values.
    active_keys : tuple
        Feature keys the model was trained on.
    use_log : bool
        Whether the target was log10-transformed (affects y-axis label).
    """
    st.subheader("🔍 Model Interpretability")

    if model is None or not active_keys:
        st.info("No model / active features available for interpretation.")
        return

    # Load training data (the subset the model was fit on)
    data_path = os.path.join(PROJECT_ROOT, "models", "train_data.npz")
    if not os.path.exists(data_path):
        st.warning(
            "`models/train_data.npz` not found. Re-run `python train_data.py` "
            "to enable permutation importance and PDP."
        )
        return

    td = np.load(data_path)
    X_all = td["X"]
    y_all = td["y"]
    mask = td["mask"] if "mask" in td.files else np.ones_like(X_all, dtype=bool)

    idx = [FEATURE_ORDER.index(k) for k in active_keys]
    rows_ok = mask[:, idx].all(axis=1)
    X_ref = X_all[rows_ok][:, idx]
    y_ref = y_all[rows_ok]

    if X_ref.shape[0] < 20:
        st.warning(
            f"Only {X_ref.shape[0]} rows available for the active feature set. "
            "Interpretability needs at least 20."
        )
        return

    st.caption(
        f"Interpretation based on **{X_ref.shape[0]} training rows** and "
        f"**{len(active_keys)} active features**."
    )

    # ── Out-of-domain warning ────────────────────────────────
    ood = _ood_flags(inputs, active_keys, X_all[:, idx])
    if ood:
        st.warning(
            "⚠️ **Out-of-domain input detected.** The current sample has values "
            "outside the training range — predictions may be unreliable."
        )
        for f in ood:
            st.markdown(
                f"- **{FEATURE_LABELS.get(f['feature'], f['feature'])}** = "
                f"{f['value']:.3f} is {f['direction']} training range "
                f"[{f['train_min']:.3f}, {f['train_max']:.3f}]"
            )

    # ── Feature importance ──────────────────────────────────
    st.markdown("#### Feature Importance")
    native_imp = _native_tree_importance(model)
    try:
        perm_imp, base_rmse = _permutation_importance(model, X_ref, y_ref)
    except Exception as e:
        perm_imp, base_rmse = None, None
        st.caption(f"Permutation importance unavailable: {e}")

    if native_imp is None and perm_imp is None:
        st.info("No importance measure available for this model.")
    else:
        st.plotly_chart(
            _make_importance_fig(native_imp, perm_imp, active_keys),
            use_container_width=True,
        )
        if base_rmse is not None:
            unit = "log10(Ksat)" if use_log else "cm/h"
            st.caption(f"Baseline RMSE on training set: **{base_rmse:.4f}** {unit}")

    # ── Partial dependence ─────────────────────────────────
    st.markdown("#### Partial Dependence Plots")
    st.caption(
        "Each curve shows the average predicted Ksat as one feature is "
        "varied across its training range, holding all others at their "
        "observed values. 🔶 marks the current sidebar input."
    )
    pdp_fig = _make_pdp_fig(model, X_ref, active_keys, inputs)
    if pdp_fig is not None:
        st.plotly_chart(pdp_fig, use_container_width=True)

    # ── Sensitivity table ──────────────────────────────────
    st.markdown("#### Sensitivity Table")
    st.caption(
        "Predicted Ksat when each feature is held at its training minimum, "
        "midpoint, and maximum. Large Δ% means the feature strongly influences "
        "the prediction."
    )
    sens_df = _make_sensitivity_table(model, X_ref, active_keys, inputs)
    if not sens_df.empty:
        st.dataframe(sens_df, use_container_width=True, hide_index=True)

    # ── CSV export ─────────────────────────────────────────
    csv_bytes = sens_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Sensitivity Table (CSV)",
        data=csv_bytes,
        file_name="feature_sensitivity.csv",
        mime="text/csv",
    )

    # ── Caveat ─────────────────────────────────────────────
    st.info(
        "**Interpretation note.** Permutation importance measures predictive "
        "reliance, not causal effect. Partial dependence assumes feature "
        "independence — correlations between sand/silt/clay mean PDPs for "
        "texture fractions should be read as *conditional* on the rest of "
        "the sample. For causal claims, use controlled experiments."
    )