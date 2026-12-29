import os
import sys
import math

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
APP_DIR = os.path.dirname(__file__)
for p in (SRC_DIR, PROJECT_ROOT, APP_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from soil_hydraulics import EnsembleModel, van_genuchten_k, van_genuchten_theta
from components.header import load_branding, render_header, inject_css
from components.sidebar import render_sidebar
from components.report import render_export_section
from components.wrc import render_wrc_section
from components.batch import render_batch_uploader, match_samples_to_wrc
from components.settings import render_settings_page, load_ai_settings
# ── transport ──
from components.transport import render_transport_section, _make_transport_fig
# ── premium additions ──
from components.validation import render_validation_section
from components.calibration import render_calibration_section
from components.interpret import render_interpret_section

# FEATURE_ORDER = ["sand", "silt", "clay", "bd", "om", "ph", "ec", "wc"]
FEATURE_ORDER = ["sand", "silt", "clay", "bd", "om", "ph"]   # dropped ec, wc
MIN_ROWS = 20
DEFAULT_VG = (0.02, 0.45, 0.02, 1.5)

TREATMENT_MARKERS = [
    "circle", "square", "diamond", "triangle-up", "triangle-down",
    "cross", "x", "star", "pentagon", "hexagon",
]

brand = load_branding("config/branding.yaml")
favicon = os.path.join(PROJECT_ROOT, brand["favicon_path"])

st.set_page_config(
    page_title=brand["app_name"],
    page_icon=favicon if os.path.exists(favicon) else "🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css(brand)
logo = render_header(brand)


def _back_to_top_button():
    st.markdown(
        """
        <a href="#top" style="
            position: fixed;
            bottom: 24px;
            right: 24px;
            z-index: 9999;
            background: #198754;
            color: white;
            padding: 10px 14px;
            border-radius: 999px;
            text-decoration: none;
            font-weight: 600;
            box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        ">⬆️ Top</a>
        """,
        unsafe_allow_html=True,
    )


st.markdown('<div id="top"></div>', unsafe_allow_html=True)


# ── Version-aware asset loading ─────────────────────────────
@st.cache_resource
def _load_current_assets():
    model_full = EnsembleModel.load(os.path.join(PROJECT_ROOT, "models"))
    model_flag = bool(getattr(model_full, "use_log_target", False))
    data_path = os.path.join(PROJECT_ROOT, "models", "train_data.npz")
    if os.path.exists(data_path):
        td = np.load(data_path)
        X = td["X"]
        y = td["y"]
        mask = td["mask"] if "mask" in td.files else np.ones_like(X, dtype=bool)
        use_log = (
            bool(td["use_log_target"][0])
            if "use_log_target" in td.files
            else model_flag
        )
        return model_full, X, y, mask, use_log
    return model_full, None, None, None, model_flag


@st.cache_resource
def _load_versioned_assets(version_id: str):
    from soil_hydraulics.registry import load_version_model
    model, td, use_log = load_version_model(
        version_id, os.path.join(PROJECT_ROOT, "models")
    )
    if td is not None:
        return model, td["X"], td["y"], td["mask"], use_log
    return model, None, None, None, use_log


def load_assets(selected_version):
    if selected_version and selected_version != "__current__":
        return _load_versioned_assets(selected_version)
    return _load_current_assets()


# ── Sidebar: brand + Navigation + Model Version + Soil Properties ──
inputs, confidence, page, selected_version = render_sidebar(brand, logo)

if page.startswith("⚙️"):
    render_settings_page(brand)
    st.stop()

# Load the chosen model version (or current models/)
try:
    model_full, X_train, y_train, train_mask, USE_LOG_TARGET = load_assets(selected_version)
except Exception as e:
    import traceback
    st.error(
        f"Model not found. Run `python train_data.py` first. "
        f"(version={selected_version}, error={e})"
    )
    st.code(traceback.format_exc())
    st.stop()

# Banner when a non-current version is selected
if selected_version and selected_version != "__current__":
    st.warning(
        f"⚠️ Viewing **version {selected_version}**. "
        "Predictions, validation, calibration, and PDF export all use this "
        "snapshot, not `models/`. Switch back to 'Current' in the sidebar to "
        "return to the default model."
    )


@st.cache_resource
def get_model_for_features(active_keys: tuple):
    if len(active_keys) == len(FEATURE_ORDER):
        return model_full
    if X_train is None or train_mask is None:
        raise RuntimeError(
            "Excluded features requested but models/train_data.npz is missing. "
            "Re-run `python train_data.py`."
        )
    idx = [FEATURE_ORDER.index(k) for k in active_keys]
    rows_ok = train_mask[:, idx].all(axis=1)
    if int(rows_ok.sum()) < MIN_ROWS:
        raise RuntimeError(
            f"Not enough rows ({int(rows_ok.sum())}) with all active features "
            f"measured. Need at least {MIN_ROWS}."
        )
    return EnsembleModel(use_log_target=USE_LOG_TARGET).fit(
        X_train[rows_ok][:, idx], y_train[rows_ok]
    )


ai_settings = load_ai_settings()

if "prev_input_section" not in st.session_state:
    st.session_state.prev_input_section = "🧪 Single Sample (Sidebar)"
if "results_section_pills" not in st.session_state:
    st.session_state.results_section_pills = "📊 Single Sample Results"
if "report_mode_choice" not in st.session_state:
    st.session_state.report_mode_choice = "Full Combined Report"
if "use_wrc_params_flag" not in st.session_state:
    st.session_state.use_wrc_params_flag = False
if "overlay_train_flag" not in st.session_state:
    st.session_state.overlay_train_flag = False

st.markdown("#### Data Input")
input_section = st.pills(
    "Select input mode",
    options=["🧪 Single Sample (Sidebar)", "📦 Batch Samples", "💧 Time-Series WRC"],
    selection_mode="single",
    default=st.session_state.prev_input_section,
    key="input_section_pills",
    label_visibility="collapsed",
)
if input_section is None:
    input_section = "🧪 Single Sample (Sidebar)"

batch_samples = None
wrc_data = None

if input_section == "🧪 Single Sample (Sidebar)":
    st.info(
        "Use the **sidebar sliders** on the left to adjust soil properties for a single sample. "
        "Predictions, K(h) curve, and 3D surface for this single sample are shown below."
    )
elif input_section == "📦 Batch Samples":
    batch_samples = render_batch_uploader()
elif input_section == "💧 Time-Series WRC":
    wrc_data = render_wrc_section()

if input_section == "📦 Batch Samples" and wrc_data is None:
    with st.expander("Time-Series WRC (optional — for matching treatments)"):
        wrc_data = render_wrc_section()

if batch_samples and wrc_data:
    batch_samples = match_samples_to_wrc(batch_samples, wrc_data)
elif batch_samples:
    batch_samples = [
        {**s, "treatment_key": None, "treatment": None, "treatment_display": None}
        for s in batch_samples
    ]

active_keys = tuple(k for k in FEATURE_ORDER if inputs[k] is not None)
active_values = [inputs[k] for k in active_keys]

try:
    model = get_model_for_features(active_keys)
except Exception as e:
    st.error(str(e))
    st.stop()

X = np.array([active_values], dtype=float)
pred, lo, hi = model.predict_with_pi(X, confidence=confidence)
pred, lo, hi = float(pred[0]), float(lo[0]), float(hi[0])

single_treatment_key = None
single_treatment = None
if wrc_data is not None and wrc_data.get("treatments"):
    first_key = next(iter(wrc_data["treatments"]))
    single_treatment_key = first_key
    single_treatment = wrc_data["treatments"][first_key]

batch_results = []
batch_preds = []
if batch_samples:
    for s in batch_samples:
        feats = s["features"]
        b_keys = tuple(k for k in FEATURE_ORDER if feats.get(k) is not None)
        b_vals = [feats[k] for k in b_keys]
        try:
            b_model = get_model_for_features(b_keys)
        except Exception as e:
            st.warning(f"Sample '{s['name']}' skipped: {e}")
            continue
        p, l, h = b_model.predict_with_pi(
            np.array([b_vals], dtype=float), confidence=confidence
        )
        p, l, h = float(p[0]), float(l[0]), float(h[0])
        batch_results.append({
            "name": s["name"],
            "features": feats,
            "model": b_model,
            "pred": p, "lo": l, "hi": h,
            "active_keys": b_keys,
            "treatment_key": s.get("treatment_key"),
            "treatment": s.get("treatment"),
            "treatment_display": s.get("treatment_display"),
        })
        batch_preds.append((p, l, h))

wrc_only_results = []
if not batch_results and wrc_data is not None and wrc_data.get("treatments"):
    for t_key, tr in wrc_data["treatments"].items():
        wrc_only_results.append({
            "name": tr.get("display_name", t_key),
            "features": inputs,
            "model": model,
            "pred": pred, "lo": lo, "hi": hi,
            "active_keys": active_keys,
            "treatment_key": t_key,
            "treatment": tr,
            "treatment_display": tr.get("display_name", t_key),
        })

if input_section != st.session_state.prev_input_section:
    st.session_state.prev_input_section = input_section
    if input_section == "📦 Batch Samples":
        st.session_state.results_section_pills = f"📈 Batch / Treatment Results ({len(batch_results) if batch_results else 0})"
        st.session_state.report_mode_choice = "Batch Samples Report" if batch_results else "Single Sample Report"
        if batch_results:
            st.session_state.overlay_train_flag = True
    elif input_section == "💧 Time-Series WRC":
        st.session_state.results_section_pills = "💧 Time-Series WRC Plots"
        st.session_state.report_mode_choice = "Time-Series WRC Report" if wrc_data else "Single Sample Report"
        if wrc_data:
            st.session_state.use_wrc_params_flag = True
            st.session_state.overlay_train_flag = True
    elif input_section == "🧪 Single Sample (Sidebar)":
        st.session_state.results_section_pills = "📊 Single Sample Results"
        st.session_state.report_mode_choice = "Single Sample Report"

if input_section == "📦 Batch Samples" and batch_results:
    st.session_state.results_section_pills = f"📈 Batch / Treatment Results ({len(batch_results)})"
    if st.session_state.report_mode_choice not in ("Batch Samples Report", "Full Combined Report"):
        st.session_state.report_mode_choice = "Batch Samples Report"

if input_section == "💧 Time-Series WRC" and wrc_data:
    st.session_state.results_section_pills = "💧 Time-Series WRC Plots"
    if st.session_state.report_mode_choice not in ("Time-Series WRC Report", "Full Combined Report"):
        st.session_state.report_mode_choice = "Time-Series WRC Report"

st.subheader("Plot Options")
opt_col1, opt_col2 = st.columns(2)
with opt_col1:
    overlay_train_3d = st.checkbox(
        "Overlay training data points on 3D surface",
        value=st.session_state.overlay_train_flag,
        key="overlay_train_flag",
        help="Show all actual lab samples (Sand, Clay, measured Ksat) as red dots on every 3D surface.",
    )
with opt_col2:
    use_wrc_params = st.checkbox(
        "Use fitted WRC parameters for K(h) curve",
        value=st.session_state.use_wrc_params_flag,
        disabled=(wrc_data is None),
        key="use_wrc_params_flag",
        help="Use fitted van Genuchten parameters (theta_r, theta_s, alpha, n) from uploaded WRC treatments.",
    )


def _fallback_vg():
    if wrc_data is not None and wrc_data.get("treatments"):
        first = next(iter(wrc_data["treatments"].values()))
        return (first["theta_r"], first["theta_s"], first["alpha"], first["n"])
    return DEFAULT_VG


def _vg_for_sample(treatment_obj):
    if use_wrc_params:
        if treatment_obj is not None:
            return (
                treatment_obj["theta_r"],
                treatment_obj["theta_s"],
                treatment_obj["alpha"],
                treatment_obj["n"],
            )
        return _fallback_vg()
    return DEFAULT_VG


H_GRID = np.logspace(-1, 3, 120)
SAND_GRID = np.linspace(10, 80, 30)
CLAY_GRID = np.linspace(5, 50, 30)
SAND_M, CLAY_M = np.meshgrid(SAND_GRID, CLAY_GRID)
SILT_M = 100 - SAND_M - CLAY_M
VALID_M = SILT_M >= 0


def _y_upper_linear(values, pad=0.1):
    finite = [v for v in values if v is not None and np.isfinite(v)]
    if not finite:
        return 1.0
    return float(max(finite)) + pad


def _y_upper_log(values, pad=0.1):
    finite = [v for v in values if v is not None and np.isfinite(v) and v > 0]
    if not finite:
        return 1.0
    return float(10 ** (np.log10(max(finite)) + pad))


def _y_lower_log(values, pad=0.1):
    finite = [v for v in values if v is not None and np.isfinite(v) and v > 0]
    if not finite:
        return 1e-6
    return float(10 ** (np.log10(min(finite)) - pad))


def _ceil_to_next_100(value: float) -> float:
    if value <= 0 or not np.isfinite(value):
        return 100.0
    return float(math.ceil(value / 100.0) * 100.0)


def _make_k_fig(p, l, hi_, title, vg_params, y_range=None):
    theta_r, theta_s, alpha, n_vg = vg_params
    k_mid = van_genuchten_k(H_GRID, p, theta_r, theta_s, alpha, n_vg)
    k_lo = van_genuchten_k(H_GRID, max(l, 1e-6), theta_r, theta_s, alpha, n_vg)
    k_hi = van_genuchten_k(H_GRID, max(hi_, 1e-6), theta_r, theta_s, alpha, n_vg)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=H_GRID, y=k_hi, mode="lines",
        line=dict(color="rgba(128,128,128,0.4)", width=0.5),
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=H_GRID, y=k_lo, mode="lines",
        fill="tonexty",
        fillcolor="rgba(128,128,128,0.25)",
        line=dict(color="rgba(128,128,128,0.4)", width=0.5),
        name=f"{int(confidence*100)}% PI",
    ))
    fig.add_trace(go.Scatter(
        x=H_GRID, y=k_mid, mode="lines",
        line=dict(color="#000000", width=2),
        name="Predicted K(h)",
    ))
    fig.update_xaxes(type="log", title="Suction |h| (cm)")
    yaxis_cfg = dict(type="log", title="K (cm/h)")
    if y_range is not None:
        yaxis_cfg["range"] = [float(y_range[0]), float(y_range[1])]
    fig.update_yaxes(**yaxis_cfg)
    fig.update_layout(
        title=title,
        hovermode="x unified",
        height=350,
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(font=dict(size=9)),
    )
    return fig


def _make_3d_fig(m, inp, keys_tuple, title, overlay_points=False, z_range=None):
    grid_cols = []
    for k in keys_tuple:
        if k == "sand":
            grid_cols.append(SAND_M[VALID_M])
        elif k == "silt":
            grid_cols.append(SILT_M[VALID_M])
        elif k == "clay":
            grid_cols.append(CLAY_M[VALID_M])
        else:
            grid_cols.append(np.full(VALID_M.sum(), inp[k]))
    Xs = np.column_stack(grid_cols)
    Z = np.full(SAND_M.shape, np.nan)
    Z[VALID_M] = m.predict(Xs)

    cmin = float(z_range[0]) if z_range is not None else None
    cmax = float(z_range[1]) if z_range is not None else None

    fig = go.Figure(go.Surface(
        z=Z, x=SAND_GRID, y=CLAY_GRID, colorscale="Viridis",
        cmin=cmin, cmax=cmax,
        contours=dict(z=dict(show=True, project_z=True, usecolormap=True)),
        colorbar=dict(title="Ksat (cm/h)"),
    ))

    if overlay_points and X_train is not None and y_train is not None:
        s_idx = FEATURE_ORDER.index("sand")
        c_idx = FEATURE_ORDER.index("clay")
        ok = (
            np.isfinite(X_train[:, s_idx])
            & np.isfinite(X_train[:, c_idx])
            & np.isfinite(y_train)
        )
        fig.add_trace(go.Scatter3d(
            x=X_train[ok, s_idx],
            y=X_train[ok, c_idx],
            z=y_train[ok],
            mode="markers",
            marker=dict(size=3, color="red", opacity=0.65),
            name="Training samples",
        ))

    scene_cfg = dict(
        xaxis_title="Sand (%)",
        yaxis_title="Clay (%)",
        zaxis_title="Ksat (cm/h)",
    )
    if z_range is not None:
        scene_cfg["zaxis"] = dict(title="Ksat (cm/h)", range=[cmin, cmax])

    fig.update_layout(
        title=title,
        scene=scene_cfg,
        height=432,
        margin=dict(l=0, r=0, t=36, b=0),
    )
    return fig


def _compute_z_range(items):
    z_vals = []
    for item in items:
        m = item["model"]
        inp = item.get("features") if item.get("features") is not None else item.get("inputs")
        if inp is None:
            continue
        keys_tuple = item.get("active_keys")
        if keys_tuple is None:
            keys_tuple = tuple(k for k in FEATURE_ORDER if inp.get(k) is not None)
        grid_cols = []
        for k in keys_tuple:
            if k == "sand":
                grid_cols.append(SAND_M[VALID_M])
            elif k == "silt":
                grid_cols.append(SILT_M[VALID_M])
            elif k == "clay":
                grid_cols.append(CLAY_M[VALID_M])
            else:
                grid_cols.append(np.full(VALID_M.sum(), inp[k]))
        Xs = np.column_stack(grid_cols)
        z_vals.extend(list(m.predict(Xs)))
    if not z_vals:
        return None
    return (float(min(z_vals)) - 0.1, float(max(z_vals)) + 0.1)


def _render_grid(items, render_fn, ncols=2):
    if not items:
        return
    rows = math.ceil(len(items) / ncols)
    for r in range(rows):
        chunk = items[r * ncols:(r + 1) * ncols]
        cols = st.columns(ncols)
        for c_idx, item in enumerate(chunk):
            with cols[c_idx]:
                render_fn(item)


def _csv_download_button(df, label, file_name):
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=file_name,
        mime="text/csv",
        use_container_width=False,
    )


# ── Ksat class badge ──
def _ksat_class(ksat_cm_h: float):
    """Return (label, emoji, color) for the Ksat class."""
    if ksat_cm_h < 0.01:
        return ("Very low", "🔴", "#C73E1D")
    if ksat_cm_h < 0.1:
        return ("Low", "🟠", "#F18F01")
    if ksat_cm_h < 1.0:
        return ("Moderate", "🟡", "#E0B000")
    if ksat_cm_h < 10.0:
        return ("High", "🟢", "#6BAA75")
    return ("Very high", "🟢", "#2E86AB")


active_batch_or_wrc = batch_results if batch_results else wrc_only_results
st.markdown("#### Results View")
# ── premium results views ──
results_options = [
    "📊 Single Sample Results",
    f"📈 Batch / Treatment Results ({len(active_batch_or_wrc)})",
    "💧 Time-Series WRC Plots",
    "🧪 Contaminant Transport",
    "✅ Model Validation",
    "📐 PI Calibration",
    "🔍 Interpretability",
]
if st.session_state.results_section_pills not in results_options:
    st.session_state.results_section_pills = results_options[0]

results_section = st.pills(
    "Select results view",
    options=results_options,
    selection_mode="single",
    key="results_section_pills",
    label_visibility="collapsed",
)
if results_section is None:
    results_section = "📊 Single Sample Results"

if results_section == "📊 Single Sample Results":
    c1, c2, c3 = st.columns(3)
    c1.metric("Ksat Prediction (cm/h)", f"{pred:.3f}")
    c2.metric(f"{int(confidence*100)}% PI Lower", f"{lo:.3f}")
    c3.metric(f"{int(confidence*100)}% PI Upper", f"{hi:.3f}")

    # ── Ksat class badge ──
    class_label, class_emoji, class_color = _ksat_class(pred)
    st.markdown(
        f"<div style='display:inline-block;padding:6px 14px;border-radius:999px;"
        f"background:{class_color};color:white;font-weight:600;font-size:0.95rem;'>"
        f"{class_emoji} Ksat class: {class_label}</div>",
        unsafe_allow_html=True,
    )

    if USE_LOG_TARGET:
        st.info(
            "Ksat was trained on a log10 scale. Predictions and PI bounds "
            "are automatically back-transformed to cm/h."
        )

    vg_single = _vg_for_sample(single_treatment if use_wrc_params else None)
    if use_wrc_params and single_treatment is not None:
        single_display = single_treatment.get("display_name", single_treatment_key)
        st.caption(
            f"Using fitted WRC parameters from treatment **{single_display}**: "
            f"θr={vg_single[0]:.4f}, θs={vg_single[1]:.4f}, "
            f"α={vg_single[2]:.4f} 1/cm, n={vg_single[3]:.3f}"
        )

    theta_r, theta_s, alpha, n_vg = vg_single
    k_mid_s = van_genuchten_k(H_GRID, pred, theta_r, theta_s, alpha, n_vg)
    k_lo_s = van_genuchten_k(H_GRID, max(lo, 1e-6), theta_r, theta_s, alpha, n_vg)
    k_hi_s = van_genuchten_k(H_GRID, max(hi, 1e-6), theta_r, theta_s, alpha, n_vg)
    all_k_single = list(k_mid_s) + list(k_lo_s) + list(k_hi_s)
    y_log_min_s = np.log10(_y_lower_log(all_k_single))
    y_log_max_s = np.log10(_y_upper_log(all_k_single))

    st.markdown("#### Hydraulic Conductivity Curve")
    st.plotly_chart(
        _make_k_fig(pred, lo, hi, "Selected Sample", vg_single,
                    y_range=[y_log_min_s, y_log_max_s]),
        use_container_width=True,
    )

    st.markdown("#### 3D Surface: Ksat across Texture Space")
    st.caption("Drag to rotate · hover for values")
    st.plotly_chart(
        _make_3d_fig(
            model, inputs, active_keys, "Selected Sample",
            overlay_points=overlay_train_3d,
        ),
        use_container_width=True,
    )

    single_df = pd.DataFrame([{
        **{k: inputs.get(k) for k in FEATURE_ORDER},
        "Ksat_pred_cm_h": pred,
        "PI_lower_cm_h": lo,
        "PI_upper_cm_h": hi,
        "confidence_level": confidence,
        "ksat_class": class_label,
    }])
    _csv_download_button(
        single_df,
        "⬇️ Download Single Sample Data (CSV)",
        "single_sample_data.csv",
    )

elif results_section.startswith("📈 Batch"):
    if not active_batch_or_wrc:
        st.info(
            "No batch samples or time-series treatments available yet. Upload a "
            "**📦 Batch Samples** CSV or a **💧 Time-Series WRC** CSV above."
        )
    else:
        if not batch_results and wrc_only_results:
            st.caption(
                "No batch CSV uploaded — showing comparison across all uploaded "
                "WRC treatments using the current sidebar properties."
            )

        st.subheader(f"Batch / Treatment Results ({len(active_batch_or_wrc)} samples)")
        table_rows = []
        for r in active_batch_or_wrc:
            f = r["features"]
            tr = r.get("treatment") if use_wrc_params else None
            cls_label, cls_emoji, _ = _ksat_class(r["pred"])
            table_rows.append({
                "Sample": r["name"],
                "Matched WRC": r.get("treatment_display") or "—",
                "Sand (%)": f.get("sand"),
                "Silt (%)": f.get("silt"),
                "Clay (%)": f.get("clay"),
                "Ksat (cm/h)": round(r["pred"], 3),
                "Class": f"{cls_emoji} {cls_label}",
                f"PI Lower ({int(confidence*100)}%)": round(r["lo"], 3),
                f"PI Upper ({int(confidence*100)}%)": round(r["hi"], 3),
                "WRC θr": f"{tr['theta_r']:.3f}" if tr else "—",
                "WRC θs": f"{tr['theta_s']:.3f}" if tr else "—",
                "WRC α": f"{tr['alpha']:.4f}" if tr else "—",
                "WRC n": f"{tr['n']:.2f}" if tr else "—",
            })
        st.dataframe(table_rows, use_container_width=True, hide_index=True)

        batch_csv_df = pd.DataFrame([
            {
                "sample": r["name"],
                **{k: r["features"].get(k) for k in FEATURE_ORDER},
                "matched_wrc": r.get("treatment_display"),
                "ksat_cm_h": r["pred"],
                "ksat_class": _ksat_class(r["pred"])[0],
                "pi_lower_cm_h": r["lo"],
                "pi_upper_cm_h": r["hi"],
                "theta_r": r["treatment"]["theta_r"] if r.get("treatment") else None,
                "theta_s": r["treatment"]["theta_s"] if r.get("treatment") else None,
                "alpha": r["treatment"]["alpha"] if r.get("treatment") else None,
                "n": r["treatment"]["n"] if r.get("treatment") else None,
            }
            for r in active_batch_or_wrc
        ])
        _csv_download_button(
            batch_csv_df,
            "⬇️ Download Batch / Treatment Results (CSV)",
            "batch_treatment_results.csv",
        )

        if USE_LOG_TARGET:
            st.info(
                "Ksat was trained on a log10 scale. Predictions and PI bounds "
                "are automatically back-transformed to cm/h."
            )

        all_k_vals = []
        for r in active_batch_or_wrc:
            vg = _vg_for_sample(r.get("treatment") if use_wrc_params else None)
            theta_r, theta_s, alpha, n_vg = vg
            all_k_vals.extend(list(van_genuchten_k(H_GRID, r["pred"], theta_r, theta_s, alpha, n_vg)))
            all_k_vals.extend(list(van_genuchten_k(H_GRID, max(r["lo"], 1e-6), theta_r, theta_s, alpha, n_vg)))
            all_k_vals.extend(list(van_genuchten_k(H_GRID, max(r["hi"], 1e-6), theta_r, theta_s, alpha, n_vg)))
        y_log_min_batch = np.log10(_y_lower_log(all_k_vals))
        y_log_max_batch = np.log10(_y_upper_log(all_k_vals))

        st.markdown("#### Hydraulic Conductivity Curves (2-column grid)")
        _render_grid(
            active_batch_or_wrc,
            lambda r: st.plotly_chart(
                _make_k_fig(
                    r["pred"], r["lo"], r["hi"],
                    r.get("treatment_display") or r["name"],
                    _vg_for_sample(r.get("treatment") if use_wrc_params else None),
                    y_range=[y_log_min_batch, y_log_max_batch],
                ),
                use_container_width=True,
            ),
            ncols=2,
        )

        st.markdown("#### 3D Surfaces: Ksat across Texture Space (2-column grid)")
        st.caption("Drag to rotate · hover for values · shared color scale")
        z_range_batch = _compute_z_range(active_batch_or_wrc)
        _render_grid(
            active_batch_or_wrc,
            lambda r: st.plotly_chart(
                _make_3d_fig(
                    r["model"], r["features"], r["active_keys"],
                    r.get("treatment_display") or r["name"],
                    overlay_points=overlay_train_3d,
                    z_range=z_range_batch,
                ),
                use_container_width=True,
            ),
            ncols=2,
        )

elif results_section == "💧 Time-Series WRC Plots":
    if wrc_data is None:
        st.info(
            "No time-series file uploaded yet. Select **💧 Time-Series WRC** above, "
            "upload a CSV (`time, h, theta1, theta2, ...`), or load the synthetic demo."
        )
    else:
        treatments = wrc_data["treatments"]
        st.subheader(f"Fitted van Genuchten Parameters ({len(treatments)} treatments)")

        param_df = pd.DataFrame({
            "Treatment": [treatments[k].get("display_name", k) for k in treatments],
            "theta_r": [treatments[k]["theta_r"] for k in treatments],
            "theta_s": [treatments[k]["theta_s"] for k in treatments],
            "alpha (1/cm)": [treatments[k]["alpha"] for k in treatments],
            "n": [treatments[k]["n"] for k in treatments],
        })
        st.dataframe(
            param_df.style.format({
                "theta_r": "{:.4f}", "theta_s": "{:.4f}",
                "alpha (1/cm)": "{:.4f}", "n": "{:.3f}",
            }),
            use_container_width=True,
            hide_index=True,
        )
        _csv_download_button(
            param_df,
            "⬇️ Download Fitted WRC Parameters (CSV)",
            "fitted_wrc_parameters.csv",
        )

        ts_df_dict = {"time": wrc_data["time"], "h": wrc_data["h_obs"]}
        for name, tr in treatments.items():
            display = tr.get("display_name", name)
            ts_df_dict[f"theta_{display}"] = tr["theta"]
        ts_df = pd.DataFrame(ts_df_dict)
        _csv_download_button(
            ts_df,
            "⬇️ Download Time-Series Data (CSV)",
            "time_series_measurements.csv",
        )

        time = wrc_data["time"]
        h_obs = wrc_data["h_obs"]
        st.markdown("#### Time-Series Measurements (θ and |h|)")

        all_theta_ts = []
        for tr in treatments.values():
            tv = tr["theta"]
            all_theta_ts.extend(list(tv[np.isfinite(tv)]))
        y_max_ts_theta = _y_upper_linear(all_theta_ts, pad=0.1)

        h_fin = [v for v in h_obs if np.isfinite(v)]
        h_max_val = float(np.nanmax(h_fin)) if len(h_fin) > 0 else 1.0
        y_max_ts_h = _ceil_to_next_100(h_max_val)
        if y_max_ts_h <= 1000:
            h_dtick = 100
        elif y_max_ts_h <= 5000:
            h_dtick = 500
        else:
            h_dtick = 1000

        fig_ts = go.Figure()
        for idx, (name, tr) in enumerate(treatments.items()):
            display = tr.get("display_name", name)
            marker_symbol = TREATMENT_MARKERS[idx % len(TREATMENT_MARKERS)]
            fig_ts.add_trace(go.Scatter(
                x=time,
                y=tr["theta"],
                mode="lines+markers",
                name=f"{display} (θ)",
                line=dict(color=tr["color"], width=2.2),
                marker=dict(
                    symbol=marker_symbol,
                    size=7,
                    color=tr["color"],
                    line=dict(width=0.8, color="white"),
                ),
            ))

        fig_ts.add_trace(go.Scatter(
            x=time, y=h_obs, mode="lines",
            name="Suction |h| (cm)",
            yaxis="y2",
            line=dict(color="#333333", width=1.8, dash="dot"),
        ))

        fig_ts.update_layout(
            xaxis_title="Time",
            yaxis=dict(title="Volumetric water content (θ)", range=[0, y_max_ts_theta]),
            yaxis2=dict(
                title="Suction |h| (cm)",
                overlaying="y",
                side="right",
                range=[0, y_max_ts_h],
                tick0=0,
                dtick=h_dtick,
            ),
            hovermode="x unified",
            height=440,
            legend=dict(
                orientation="h",
                yanchor="bottom", y=1.04,
                xanchor="left", x=0,
                font=dict(size=10),
                itemsizing="constant",
                bgcolor="rgba(255,255,255,0.9)",
            ),
        )
        st.plotly_chart(fig_ts, use_container_width=True)

        wrc_view_mode = st.radio(
            "Water Retention Curves layout",
            options=["Grid (2 columns)", "Single combined plot"],
            horizontal=True,
            key="wrc_view_mode",
        )

        h_min = max(
            1e-2,
            float(np.nanmin(h_obs[np.isfinite(h_obs) & (h_obs > 0)]))
            if np.any(np.isfinite(h_obs) & (h_obs > 0)) else 0.1,
        )
        h_max = max(1e1, float(np.nanmax(h_obs[np.isfinite(h_obs)])) * 1.2)
        h_grid = np.logspace(np.log10(h_min), np.log10(h_max), 200)

        all_theta_vals = []
        for tr in treatments.values():
            tv = tr["theta"]
            mask = np.isfinite(h_obs) & np.isfinite(tv)
            all_theta_vals.extend(tv[mask])
            all_theta_vals.extend(
                van_genuchten_theta(h_grid, tr["theta_r"], tr["theta_s"], tr["alpha"], tr["n"])
            )
        y_max_theta = _y_upper_linear(all_theta_vals, pad=0.1)

        tr_items = list(treatments.items())

        if wrc_view_mode == "Grid (2 columns)":
            st.markdown("#### Water Retention Curves per Treatment (2-column grid)")

            def _plot_single_wrc(item):
                name, tr = item
                display = tr.get("display_name", name)
                theta_vals = tr["theta"]
                mask = np.isfinite(h_obs) & np.isfinite(theta_vals)
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=np.abs(h_obs[mask]), y=theta_vals[mask],
                    mode="markers", name="Observed",
                    marker=dict(color=tr["color"], size=7, opacity=0.75),
                ))
                theta_fit = van_genuchten_theta(
                    h_grid, tr["theta_r"], tr["theta_s"], tr["alpha"], tr["n"]
                )
                fig.add_trace(go.Scatter(
                    x=h_grid, y=theta_fit, mode="lines",
                    name="Fitted van Genuchten",
                    line=dict(color=tr["color"], width=2.5),
                ))
                fig.update_xaxes(type="log", title="Suction |h| (cm)")
                fig.update_yaxes(title="Volumetric water content (θ)",
                                 range=[0, y_max_theta])
                fig.update_layout(
                    title=display,
                    hovermode="x unified",
                    height=310,
                    margin=dict(l=40, r=20, t=40, b=40),
                )
                st.plotly_chart(fig, use_container_width=True)

            _render_grid(tr_items, _plot_single_wrc, ncols=2)
        else:
            st.markdown("#### Water Retention Curves — All Treatments Combined")
            fig_all = go.Figure()
            for idx, (name, tr) in enumerate(treatments.items()):
                display = tr.get("display_name", name)
                theta_vals = tr["theta"]
                mask = np.isfinite(h_obs) & np.isfinite(theta_vals)
                marker_symbol = TREATMENT_MARKERS[idx % len(TREATMENT_MARKERS)]
                fig_all.add_trace(go.Scatter(
                    x=np.abs(h_obs[mask]), y=theta_vals[mask],
                    mode="markers",
                    name=f"{display} observed",
                    marker=dict(color=tr["color"], size=7, opacity=0.75, symbol=marker_symbol),
                ))
                theta_fit = van_genuchten_theta(
                    h_grid, tr["theta_r"], tr["theta_s"], tr["alpha"], tr["n"]
                )
                fig_all.add_trace(go.Scatter(
                    x=h_grid, y=theta_fit, mode="lines",
                    name=f"{display} fitted",
                    line=dict(color=tr["color"], width=2.5),
                ))
            fig_all.update_xaxes(type="log", title="Suction |h| (cm)")
            fig_all.update_yaxes(
                title="Volumetric water content (θ)",
                range=[0, y_max_theta],
            )
            fig_all.update_layout(
                title=dict(
                    text="Water Retention Curves — All Treatments",
                    y=0.98,
                    yanchor="top",
                    x=0.01,
                    xanchor="left",
                ),
                hovermode="x unified",
                height=540,
                margin=dict(l=60, r=40, t=120, b=60),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.12,
                    xanchor="left",
                    x=0,
                    font=dict(size=9),
                    bgcolor="rgba(255,255,255,0.9)",
                    itemsizing="constant",
                ),
            )
            st.plotly_chart(fig_all, use_container_width=True)

        wrc_obs_rows = []
        wrc_fit_rows = []
        for name, tr in treatments.items():
            display = tr.get("display_name", name)
            tv = tr["theta"]
            mask = np.isfinite(h_obs) & np.isfinite(tv)
            for h_v, t_v in zip(np.abs(h_obs[mask]), tv[mask]):
                wrc_obs_rows.append({
                    "treatment": display,
                    "suction_cm": float(h_v),
                    "theta_observed": float(t_v),
                })
            theta_fit = van_genuchten_theta(
                h_grid, tr["theta_r"], tr["theta_s"], tr["alpha"], tr["n"]
            )
            for h_v, t_v in zip(h_grid, theta_fit):
                wrc_fit_rows.append({
                    "treatment": display,
                    "suction_cm": float(h_v),
                    "theta_fitted": float(t_v),
                })

        c_wrc1, c_wrc2 = st.columns(2)
        with c_wrc1:
            _csv_download_button(
                pd.DataFrame(wrc_obs_rows),
                "⬇️ Download WRC Observed Data (CSV)",
                "wrc_observed_data.csv",
            )
        with c_wrc2:
            _csv_download_button(
                pd.DataFrame(wrc_fit_rows),
                "⬇️ Download WRC Fitted Curves (CSV)",
                "wrc_fitted_curves.csv",
            )

        matched_by_key = {}
        if batch_results:
            matched_by_key = {
                r.get("treatment_key"): r
                for r in batch_results
                if r.get("treatment_key")
            }

        wrc_k_items = []
        for name, tr in treatments.items():
            matched_r = matched_by_key.get(name)
            ksat_p = matched_r["pred"] if matched_r else pred
            ksat_lo = matched_r["lo"] if matched_r else lo
            ksat_hi = matched_r["hi"] if matched_r else hi
            wrc_k_items.append((name, tr, ksat_p, ksat_lo, ksat_hi))

        all_k_vals = []
        for name, tr, ksat_p, ksat_lo, ksat_hi in wrc_k_items:
            vg = _vg_for_sample(tr) if use_wrc_params else DEFAULT_VG
            theta_r, theta_s, alpha, n_vg = vg
            all_k_vals.extend(list(van_genuchten_k(H_GRID, ksat_p, theta_r, theta_s, alpha, n_vg)))
            all_k_vals.extend(list(van_genuchten_k(H_GRID, max(ksat_lo, 1e-6), theta_r, theta_s, alpha, n_vg)))
            all_k_vals.extend(list(van_genuchten_k(H_GRID, max(ksat_hi, 1e-6), theta_r, theta_s, alpha, n_vg)))
        y_log_min_k_wrc = np.log10(_y_lower_log(all_k_vals))
        y_log_max_k_wrc = np.log10(_y_upper_log(all_k_vals))

        k_view_mode = st.radio(
            "Hydraulic Conductivity Curves layout",
            options=["Grid (2 columns)", "Single combined plot"],
            horizontal=True,
            key="k_view_mode",
        )

        if k_view_mode == "Grid (2 columns)":
            st.markdown("#### Hydraulic Conductivity Curves per Treatment (2-column grid)")
            _render_grid(
                wrc_k_items,
                lambda item: st.plotly_chart(
                    _make_k_fig(
                        item[2], item[3], item[4],
                        item[1].get("display_name", item[0]),
                        _vg_for_sample(item[1]) if use_wrc_params else DEFAULT_VG,
                        y_range=[y_log_min_k_wrc, y_log_max_k_wrc],
                    ),
                    use_container_width=True,
                ),
                ncols=2,
            )
        else:
            st.markdown("#### Hydraulic Conductivity Curves — All Treatments Combined")
            fig_k_all = go.Figure()
            for idx, (name, tr, ksat_p, ksat_lo, ksat_hi) in enumerate(wrc_k_items):
                display = tr.get("display_name", name)
                vg = _vg_for_sample(tr) if use_wrc_params else DEFAULT_VG
                theta_r, theta_s, alpha, n_vg = vg
                k_mid = van_genuchten_k(H_GRID, ksat_p, theta_r, theta_s, alpha, n_vg)
                k_hi = van_genuchten_k(H_GRID, max(ksat_hi, 1e-6), theta_r, theta_s, alpha, n_vg)
                k_lo = van_genuchten_k(H_GRID, max(ksat_lo, 1e-6), theta_r, theta_s, alpha, n_vg)
                fig_k_all.add_trace(go.Scatter(
                    x=H_GRID, y=k_hi, mode="lines",
                    line=dict(color=tr["color"], width=0.5), showlegend=False,
                ))
                rgb = tuple(int(tr["color"].lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
                fig_k_all.add_trace(go.Scatter(
                    x=H_GRID, y=k_lo, mode="lines",
                    fill="tonexty",
                    fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.15)",
                    line=dict(color=tr["color"], width=0.5),
                    name=f"{display} {int(confidence*100)}% PI",
                ))
                fig_k_all.add_trace(go.Scatter(
                    x=H_GRID, y=k_mid, mode="lines",
                    line=dict(color=tr["color"], width=2.4),
                    name=display,
                ))
            fig_k_all.update_xaxes(type="log", title="Suction |h| (cm)")
            fig_k_all.update_yaxes(
                type="log", title="K (cm/h)",
                range=[y_log_min_k_wrc, y_log_max_k_wrc],
            )
            fig_k_all.update_layout(
                title=dict(
                    text="Hydraulic Conductivity Curves — All Treatments",
                    y=0.98,
                    yanchor="top",
                    x=0.01,
                    xanchor="left",
                ),
                hovermode="x unified",
                height=540,
                margin=dict(l=60, r=40, t=120, b=60),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.12,
                    xanchor="left",
                    x=0,
                    font=dict(size=9),
                    bgcolor="rgba(255,255,255,0.9)",
                    itemsizing="constant",
                ),
            )
            st.plotly_chart(fig_k_all, use_container_width=True)

        k_curve_rows = []
        for name, tr, ksat_p, ksat_lo, ksat_hi in wrc_k_items:
            display = tr.get("display_name", name)
            vg = _vg_for_sample(tr) if use_wrc_params else DEFAULT_VG
            theta_r, theta_s, alpha, n_vg = vg
            k_mid = van_genuchten_k(H_GRID, ksat_p, theta_r, theta_s, alpha, n_vg)
            k_lo = van_genuchten_k(H_GRID, max(ksat_lo, 1e-6), theta_r, theta_s, alpha, n_vg)
            k_hi = van_genuchten_k(H_GRID, max(ksat_hi, 1e-6), theta_r, theta_s, alpha, n_vg)
            for h_v, km, kl, kh in zip(H_GRID, k_mid, k_lo, k_hi):
                k_curve_rows.append({
                    "treatment": display,
                    "suction_cm": float(h_v),
                    "K_mid_cm_h": float(km),
                    "K_lower_cm_h": float(kl),
                    "K_upper_cm_h": float(kh),
                })
        _csv_download_button(
            pd.DataFrame(k_curve_rows),
            "⬇️ Download K(h) Curve Data (CSV)",
            "kh_curves_data.csv",
        )

        matched_wrc_3d = []
        if batch_results:
            by_key = {r.get("treatment_key"): r for r in batch_results if r.get("treatment_key")}
            for name, tr in treatments.items():
                r = by_key.get(name)
                if r is not None:
                    matched_wrc_3d.append(r)

        if matched_wrc_3d:
            z_range_wrc = _compute_z_range(matched_wrc_3d)
            st.markdown("#### 3D Ksat Surfaces per Treatment (2-column grid)")
            st.caption("Drag to rotate · hover for values · shared color scale")
            _render_grid(
                matched_wrc_3d,
                lambda r: st.plotly_chart(
                    _make_3d_fig(
                        r["model"], r["features"], r["active_keys"],
                        r.get("treatment_display") or r["name"],
                        overlay_points=overlay_train_3d,
                        z_range=z_range_wrc,
                    ),
                    use_container_width=True,
                ),
                ncols=2,
            )
        else:
            st.info(
                "Time-series `theta*` columns contain only water-retention measurements "
                "(no sand/silt/clay/bd/om/ph), so a per-treatment 3D Ksat surface "
                "requires a matching **Batch Samples** CSV. Showing the sidebar sample surface."
            )
            st.markdown("#### 3D Ksat Surface (Sidebar Sample)")
            st.plotly_chart(
                _make_3d_fig(
                    model, inputs, active_keys, "Sidebar Sample",
                    overlay_points=overlay_train_3d,
                ),
                use_container_width=True,
            )

# ── transport results view ──────────────────────────────
elif results_section == "🧪 Contaminant Transport":
    st.subheader("Contaminant Fate & Transport")
    st.caption(
        "Uses the predicted Ksat and its PI band as the flow velocity driver. "
        "Retardation R = 1 + (ρb/θ)·Kd. Decay uses a first-order rate from the "
        "contaminant half-life."
    )

    transport_state = render_transport_section(
        pred_ksat=pred,
        lo_ksat=lo,
        hi_ksat=hi,
        inputs=inputs,
        confidence=confidence,
    )

    if transport_state is not None:
        # ── remember transport state for PDF export ──
        st.session_state["transport_state"] = transport_state

        # ── Breakthrough curve CSV ──────────────────────────
        bt_df = pd.DataFrame({
            "time_h": transport_state["t"],
            "C_mid": transport_state["C_mid"],
            "C_lo": transport_state["C_lo"],
            "C_hi": transport_state["C_hi"],
        })
        _csv_download_button(
            bt_df,
            "⬇️ Download Breakthrough Curve (CSV)",
            "breakthrough_curve.csv",
        )

        # ── Profile CSV ─────────────────────────────────────
        prof_df = pd.DataFrame({
            "distance_cm": transport_state["x_grid"],
            "C_mid": transport_state["Cx_mid"],
            "C_lo": transport_state["Cx_lo"],
            "C_hi": transport_state["Cx_hi"],
        })
        _csv_download_button(
            prof_df,
            "⬇️ Download Concentration Profile (CSV)",
            "concentration_profile.csv",
        )

        # ── Uploaded observations (if any) ──────────────────
        obs_df = transport_state.get("observed_bt_df")
        if obs_df is not None and not obs_df.empty:
            _csv_download_button(
                obs_df,
                "⬇️ Download Uploaded Observations (CSV)",
                "breakthrough_observations.csv",
            )

        # ── Custom contaminant table (if any) ───────────────
        custom = transport_state.get("custom_contaminants") or {}
        if custom:
            custom_df = pd.DataFrame([
                {"name": k, **v} for k, v in custom.items()
            ])
            _csv_download_button(
                custom_df,
                "⬇️ Download Custom Contaminant Table (CSV)",
                "custom_contaminants.csv",
            )

# ── premium validation / calibration / interpretability views ──
elif results_section == "✅ Model Validation":
    render_validation_section(
        model_full, X_train, y_train, use_log=USE_LOG_TARGET
    )

elif results_section == "📐 PI Calibration":
    render_calibration_section(
        model_full, X_train, y_train, use_log=USE_LOG_TARGET
    )

elif results_section == "🔍 Interpretability":
    render_interpret_section(
        model, inputs, active_keys, use_log=USE_LOG_TARGET
    )

with st.expander("⬇️ Export Data Used in Plots (CSV)"):
    if X_train is not None and y_train is not None:
        train_df = pd.DataFrame(X_train, columns=FEATURE_ORDER)
        train_df["ksat"] = y_train
        if train_mask is not None:
            for i, col in enumerate(FEATURE_ORDER):
                train_df[f"{col}_measured"] = train_mask[:, i]
        _csv_download_button(
            train_df,
            "⬇️ Download Training Data (CSV)",
            "training_data.csv",
        )
    else:
        st.caption("Training data not available in `models/train_data.npz`.")

    grid_cols = []
    for k in active_keys:
        if k == "sand":
            grid_cols.append(SAND_M[VALID_M])
        elif k == "silt":
            grid_cols.append(SILT_M[VALID_M])
        elif k == "clay":
            grid_cols.append(CLAY_M[VALID_M])
        else:
            grid_cols.append(np.full(VALID_M.sum(), inputs[k]))
    Xs_grid = np.column_stack(grid_cols)
    Z_grid = model.predict(Xs_grid)
    surface_df = pd.DataFrame({
        "sand": SAND_M[VALID_M],
        "silt": SILT_M[VALID_M],
        "clay": CLAY_M[VALID_M],
        "ksat_pred": Z_grid,
    })
    _csv_download_button(
        surface_df,
        "⬇️ Download 3D Surface Grid Data (CSV)",
        "ksat_3d_surface_grid.csv",
    )

with st.expander("Uncertainty Calibration Report"):
    idx = [FEATURE_ORDER.index(k) for k in active_keys]
    n_used = int(train_mask[:, idx].all(axis=1).sum()) if train_mask is not None else "—"
    st.markdown(f"""
    - **Nominal coverage**: {int(confidence*100)}%
    - **Residual std**: {model.residual_std:.3f} {'(log10 space)' if USE_LOG_TARGET else 'cm/h'}
    - **Mean PI width (single sample)**: {hi - lo:.3f} cm/h
    - **Active features**: {', '.join(active_keys)}
    - **Training rows used**: {n_used}
    """)

# ── pass transport_state to PDF export ──
transport_state_for_pdf = st.session_state.get("transport_state", None)

render_export_section(
    brand, inputs, confidence, pred, lo, hi,
    model.residual_std, model,
    wrc_data=wrc_data,
    batch_results=batch_results if batch_results else None,
    batch_preds=batch_preds if batch_preds else None,
    use_wrc_params=use_wrc_params,
    overlay_train=overlay_train_3d,
    X_train=X_train,
    y_train=y_train,
    ai_settings=ai_settings,
    transport_state=transport_state_for_pdf,
)

_back_to_top_button()

st.markdown("---")
st.caption(brand["footer_text"])