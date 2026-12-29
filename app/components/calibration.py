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

from soil_hydraulics.uncertainty import calibration_curve

FEATURE_ORDER = ["sand", "silt", "clay", "bd", "om", "ph", "ec", "wc"]


# ─────────────────────────────────────────────────────────────
# Conformal vs normality comparison
# ─────────────────────────────────────────────────────────────
def _conformal_quantile_check(model, y_val, X_val, confidence=0.95):
    """
    Compare conformal vs normality PI coverage on the held-out set.

    Returns None if no conformal quantile is stored for `confidence`.
    """
    try:
        cq = getattr(model, "conformal_q", {}) or {}
        q = cq.get(confidence)
        if q is None:
            # Try the nearest stored level >= confidence
            if cq:
                levels = sorted(cq.keys())
                ge = [l for l in levels if l >= confidence]
                if ge:
                    q = cq[ge[0]]
        if q is None:
            return None

        X_val = np.asarray(X_val, dtype=float)
        y_val = np.asarray(y_val, dtype=float)

        # Work in model space (log10 if use_log_target), then back-transform
        use_log = bool(getattr(model, "use_log_target", False))
        pred_model = model._predict_base(model.scaler.transform(X_val))
        lo_model = pred_model - q
        hi_model = pred_model + q

        if use_log:
            lo = 10 ** lo_model
            hi = 10 ** hi_model
        else:
            lo = lo_model
            hi = hi_model

        emp = float(np.mean((y_val >= lo) & (y_val <= hi)))
        width = float(np.mean(hi - lo))

        return {
            "q": float(q),
            "empirical": emp,
            "width": width,
            "n": int(len(y_val)),
        }
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────
# Calibration curve plot
# ─────────────────────────────────────────────────────────────
def _make_calibration_fig(levels, empirical, width, nominal_95_empirical=None):
    """
    Two-panel figure:
      Left  — nominal vs empirical coverage (the calibration curve)
      Right — mean PI width vs nominal level
    """
    levels = list(levels)
    empirical = list(empirical)
    width = list(width)

    fig = go.Figure()

    # 1:1 reference line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        line=dict(color="#333333", width=1.4, dash="dash"),
        name="Perfect calibration",
    ))

    fig.add_trace(go.Scatter(
        x=levels, y=empirical, mode="lines+markers",
        line=dict(color="#2E86AB", width=2.5),
        marker=dict(size=9, color="#2E86AB",
                    line=dict(width=1, color="white")),
        name="Empirical coverage",
        text=[f"{e*100:.1f}%" for e in empirical],
        textposition="top center",
        hovertemplate="Nominal %{x:.0%}<br>Empirical %{y:.1%}<extra></extra>",
    ))

    # Highlight the 95% point if present
    if nominal_95_empirical is not None:
        fig.add_trace(go.Scatter(
            x=[0.95], y=[nominal_95_empirical], mode="markers",
            marker=dict(size=14, color="#C73E1D", symbol="diamond",
                        line=dict(width=1.5, color="white")),
            name=f"95% → {nominal_95_empirical*100:.1f}%",
        ))

    fig.update_xaxes(
        title_text="Nominal coverage level",
        range=[0.45, 1.02],
        tickformat=".0%",
    )
    fig.update_yaxes(
        title_text="Empirical coverage (fraction of held-out y inside PI)",
        range=[0.45, 1.02],
        tickformat=".0%",
    )
    fig.update_layout(
        title="PI Calibration Curve",
        height=440,
        margin=dict(l=50, r=30, t=50, b=50),
        legend=dict(font=dict(size=10), orientation="h",
                    yanchor="bottom", y=-0.22, xanchor="left", x=0),
    )
    return fig


def _make_width_fig(levels, width):
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[f"{int(l*100)}%" for l in levels],
        y=width,
        marker=dict(color="#A23B72"),
        text=[f"{w:.3f}" for w in width],
        textposition="outside",
        name="Mean PI width",
    ))
    fig.update_xaxes(title_text="Nominal level")
    fig.update_yaxes(title_text="Mean PI width (cm/h)")
    fig.update_layout(
        title="PI Width vs. Nominal Level",
        height=300,
        margin=dict(l=50, r=30, t=40, b=40),
        showlegend=False,
    )
    return fig


def _make_reliability_table(levels, empirical, width):
    rows = []
    for lv, em, w in zip(levels, empirical, width):
        diff = em - lv
        verdict = (
            "✅ Well calibrated" if abs(diff) <= 0.05
            else ("⚠️ Slightly under" if diff < 0 else "⚠️ Slightly over")
        )
        rows.append({
            "Nominal": f"{lv*100:.0f}%",
            "Empirical": f"{em*100:.1f}%",
            "Δ (emp − nom)": f"{diff*100:+.1f}%",
            "Mean PI width (cm/h)": f"{w:.3f}",
            "Verdict": verdict,
        })
    return pd.DataFrame(rows)


def _coverage_verdict(empirical_95):
    if empirical_95 is None or not np.isfinite(empirical_95):
        return None
    diff = empirical_95 - 0.95
    if abs(diff) <= 0.03:
        return ("success", f"✅ Well calibrated at 95% (empirical = {empirical_95*100:.1f}%)")
    if diff < 0:
        return ("warning", f"⚠️ Under-covering at 95% (empirical = {empirical_95*100:.1f}%). "
                           f"Intervals are too narrow — conformal prediction should help.")
    return ("info", f"ℹ️ Over-covering at 95% (empirical = {empirical_95*100:.1f}%). "
                    f"Intervals are conservative.")


# ─────────────────────────────────────────────────────────────
# Main renderer
# ─────────────────────────────────────────────────────────────
def render_calibration_section(model_full, X_train, y_train, use_log=False):
    """
    Render the PI Calibration section.

    Uses `calibration_curve` from `soil_hydraulics.uncertainty` on the
    held-out validation split (recreated identically to training).
    """
    st.subheader("📐 Prediction Interval Calibration")

    if X_train is None or y_train is None:
        st.warning(
            "Training data not available in `models/train_data.npz`. "
            "Re-run `python train_data.py`."
        )
        return

    st.caption(
        "A nominal 95% interval should contain ~95% of held-out observations. "
        "This section checks whether that actually holds."
    )

    # ── Recreate held-out validation split ─────────────────
    from sklearn.model_selection import train_test_split
    try:
        _, X_val, _, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42
        )
    except Exception as e:
        st.error(f"Could not recreate validation split: {e}")
        return

    levels_default = (0.50, 0.80, 0.90, 0.95, 0.99)
    st.markdown("#### Confidence Levels to Sweep")
    levels = st.multiselect(
        "Pick nominal coverage levels",
        options=[0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99],
        default=list(levels_default),
        key="cal_levels",
    )
    if not levels:
        st.info("Select at least one confidence level.")
        return
    levels = tuple(sorted(levels))

    # ── Compute calibration ─────────────────────────────────
    try:
        report = calibration_curve(model_full, X_val, y_val, levels=levels)
    except Exception as e:
        st.error(f"Calibration computation failed: {e}")
        return

    emp = report["empirical"]
    width = report["width"]
    r2 = report["r2"]

    # ── Headline verdict ───────────────────────────────────
    emp_95 = None
    if 0.95 in levels:
        idx95 = list(levels).index(0.95)
        emp_95 = emp[idx95]
    if emp_95 is not None:
        kind, msg = _coverage_verdict(emp_95)
        getattr(st, kind)(msg)

    # ── Metric cards ───────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    c1.metric("R² (held-out)", f"{r2:.4f}" if np.isfinite(r2) else "—")
    if emp_95 is not None:
        c2.metric("Empirical @ 95%", f"{emp_95*100:.1f}%",
                  delta=f"{(emp_95-0.95)*100:+.1f}% vs nominal",
                  delta_color="normal" if abs(emp_95-0.95) <= 0.05 else "off")
    c3.metric("Held-out N", f"{len(y_val)}")

    # ── Conformal vs normality comparison ───────────────────
    conf_check = _conformal_quantile_check(model_full, y_val, X_val, confidence=0.95)
    if conf_check is not None:
        st.markdown("#### Conformal vs. Normality PI (95%)")
        cc1, cc2, cc3 = st.columns(3)
        cc1.metric("Conformal quantile q", f"{conf_check['q']:.4f}")
        cc2.metric(
            "Conformal empirical coverage",
            f"{conf_check['empirical']*100:.1f}%",
            delta=f"{(conf_check['empirical']-0.95)*100:+.1f}% vs nominal",
            delta_color=(
                "normal" if abs(conf_check['empirical'] - 0.95) <= 0.03 else "off"
            ),
        )
        cc3.metric("Conformal mean width", f"{conf_check['width']:.4f}")
        if conf_check["empirical"] >= 0.93:
            st.success(
                "✅ Split-conformal PI achieves near-nominal coverage on the "
                "held-out set. This is the preferred PI for reporting."
            )
        else:
            st.warning(
                "⚠️ Conformal coverage is below nominal on this held-out set. "
                "This can happen if the calibration split differs from the "
                "test distribution, or if the sample is small."
            )

    # ── Calibration curve ───────────────────────────────────
    st.markdown("#### Calibration Curve")
    st.caption(
        "Points on the dashed line mean the intervals are honest. "
        "Points below the line mean the intervals are too narrow (under-covering); "
        "points above mean they are too wide (over-covering)."
    )
    st.plotly_chart(
        _make_calibration_fig(levels, emp, width, emp_95),
        use_container_width=True,
    )

    # ── Width plot ─────────────────────────────────────────
    st.markdown("#### Interval Width vs. Nominal Level")
    st.caption(
        "Interval width should grow monotonically with the nominal level. "
        "If it doesn't, the residual distribution is non-normal or the model "
        "has heteroscedastic errors."
    )
    st.plotly_chart(_make_width_fig(levels, width), use_container_width=True)

    # ── Reliability table ──────────────────────────────────
    st.markdown("#### Reliability Table")
    rel_df = _make_reliability_table(levels, emp, width)
    st.dataframe(rel_df, use_container_width=True, hide_index=True)

    # ── Download ───────────────────────────────────────────
    csv_bytes = rel_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Calibration Table (CSV)",
        data=csv_bytes,
        file_name="pi_calibration_report.csv",
        mime="text/csv",
    )

    # ── Point predictions vs observed (small diagnostic) ───
    st.markdown("#### Point Prediction Error on Held-Out Set")
    y_pred = model_full.predict(X_val)
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    rmse = float(np.sqrt(mean_squared_error(y_val, y_pred)))
    mae = float(mean_absolute_error(y_val, y_pred))
    bias = float(np.mean(y_pred - y_val))

    c1, c2, c3 = st.columns(3)
    c1.metric("RMSE", f"{rmse:.4f}")
    c2.metric("MAE", f"{mae:.4f}")
    c3.metric("Bias", f"{bias:+.4f}")

    # ── Caveat ─────────────────────────────────────────────
    st.info(
        "**Interpretation note.** The held-out split is the same 20% used "
        "during training to compute `residual_std` and the conformal quantile, "
        "so the calibration curve here reflects the residual distribution *the "
        "model was calibrated on*. For a strictly honest external check, feed an "
        "independent dataset through the Model Validation section's upload path. "
        "Split-conformal prediction gives a finite-sample coverage guarantee "
        "under exchangeability — it is the preferred PI when normality is "
        "doubtful."
    )