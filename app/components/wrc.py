import io
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from soil_hydraulics import van_genuchten_theta, fit_vg_retention

TREATMENT_COLORS = [
    "#2E86AB", "#A23B72", "#F18F01", "#C73E1D",
    "#6BAA75", "#7D4E57", "#1B998B", "#8E5572",
]


def _make_template_csv(n_treatments: int = 3) -> bytes:
    t = np.linspace(0, 48, 13)
    h = 5 + 195 * (t / 48) ** 1.6
    data = {"time": np.round(t, 1), "h": np.round(h, 1)}
    for i in range(1, n_treatments + 1):
        base = 0.43 - 0.005 * i
        data[f"theta{i}"] = np.round(base / (1 + (0.02 * h) ** 1.5) + 0.02, 4)
    df = pd.DataFrame(data)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _make_sample_single() -> bytes:
    df = pd.DataFrame({
        "time": [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48],
        "h":    [5, 12, 25, 45, 75, 120, 180, 260, 360, 480, 620, 780, 950],
        "theta1": [0.420, 0.405, 0.385, 0.360, 0.330, 0.295,
                   0.255, 0.215, 0.180, 0.150, 0.125, 0.105, 0.090],
    })
    return df.to_csv(index=False).encode("utf-8")


def _make_sample_multi() -> bytes:
    df = pd.DataFrame({
        "time": [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48],
        "h":    [5, 12, 25, 45, 75, 120, 180, 260, 360, 480, 620, 780, 950],
        "theta1": [0.420, 0.405, 0.385, 0.360, 0.330, 0.295,
                   0.255, 0.215, 0.180, 0.150, 0.125, 0.105, 0.090],
        "theta2": [0.390, 0.370, 0.345, 0.315, 0.280, 0.245,
                   0.205, 0.170, 0.140, 0.115, 0.095, 0.080, 0.065],
        "theta3": [0.440, 0.425, 0.405, 0.380, 0.350, 0.315,
                   0.275, 0.235, 0.195, 0.160, 0.130, 0.105, 0.085],
    })
    return df.to_csv(index=False).encode("utf-8")


def _detect_theta_cols(df: pd.DataFrame):
    return [
        c for c in df.columns
        if re.match(r"^theta(\d+|_\d+)?$", str(c).strip(), flags=re.IGNORECASE)
    ]


def _validate(df: pd.DataFrame):
    errors = []
    if "time" not in df.columns:
        errors.append("Missing required column **`time`**.")
    if "h" not in df.columns:
        errors.append("Missing required column **`h`** (suction in cm, positive).")
    theta_cols = _detect_theta_cols(df)
    if not theta_cols:
        errors.append("Missing treatment column: **`theta`**, **`theta1`**, **`theta2`**, ...")
    return errors, theta_cols


@st.dialog("CSV Format Guide", width="large")
def _show_format_guide():
    st.markdown(
        "Your file needs **3 types of columns**: `time`, `h`, and one or more "
        "treatment columns (`theta1`, `theta2`, ...)."
    )
    st.info(
        "**Do not include pH, EC, BD, or OM in this time-series file.** "
        "Those are static soil properties — enter them manually in the sidebar."
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown(
            "<div style='background:#2E86AB15;border-left:4px solid #2E86AB;"
            "padding:10px 14px;border-radius:6px;'>"
            "<div style='font-weight:700;color:#2E86AB;'>time</div>"
            "<div style='font-size:0.85rem;color:#444;'>Elapsed time "
            "(hours, minutes, or any unit)</div></div>",
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            "<div style='background:#A23B7215;border-left:4px solid #A23B72;"
            "padding:10px 14px;border-radius:6px;'>"
            "<div style='font-weight:700;color:#A23B72;'>h</div>"
            "<div style='font-size:0.85rem;color:#444;'>Suction / "
            "pressure head magnitude in cm (positive)</div></div>",
            unsafe_allow_html=True,
        )
    with col_c:
        st.markdown(
            "<div style='background:#F18F0115;border-left:4px solid #F18F01;"
            "padding:10px 14px;border-radius:6px;'>"
            "<div style='font-weight:700;color:#B26A00;'>theta1, theta2, ...</div>"
            "<div style='font-size:0.85rem;color:#444;'>Volumetric water "
            "content per treatment (cm³/cm³)</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown(" ")
    st.markdown("**Example**")
    example = pd.DataFrame({
        "time": [0, 8, 16, 24, 32, 40, 48],
        "h":    [5, 25, 75, 180, 360, 620, 950],
        "theta1": [0.420, 0.385, 0.330, 0.255, 0.180, 0.125, 0.090],
        "theta2": [0.390, 0.345, 0.280, 0.205, 0.140, 0.095, 0.065],
    })
    st.dataframe(example, use_container_width=True, hide_index=True)

    with st.expander("Rules & unit conversion tips", expanded=True):
        st.markdown(
            """
            - **Single treatment**: use `theta` or `theta1`.
            - **Multiple treatments**: add `theta1`, `theta2`, `theta3`, ...
            - **Suction `h`** must be **positive** (magnitude).
            - **kPa → cm** of water: multiply kPa by **10.2**.
            - **hPa / mbar → cm**: multiply by **1.02**.
            - **Gravimetric → volumetric**: multiply by **bulk density** (g/cm³).
            - Each treatment is fitted independently to a van Genuchten curve.
            - Blank cells are ignored per treatment.
            """
        )

    st.divider()
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            label="⬇️ Blank template (3 treatments)",
            data=_make_template_csv(3),
            file_name="wrc_template.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="⬇️ Sample: single treatment",
            data=_make_sample_single(),
            file_name="sample_single.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl3:
        st.download_button(
            label="⬇️ Sample: 3 treatments",
            data=_make_sample_multi(),
            file_name="sample_multi.csv",
            mime="text/csv",
            use_container_width=True,
        )


def render_wrc_section():
    st.subheader("Water Retention Curve from Time-Series Measurements")

    with st.container(border=True):
        top_left, top_right = st.columns([3, 1])
        with top_left:
            st.markdown("#### Upload your measurements")
        with top_right:
            if st.button("📋 Format guide", use_container_width=True):
                _show_format_guide()

        uploaded = st.file_uploader(
            "Drop a CSV or Excel file (time, h, theta1, theta2, ...)",
            type=["csv", "xlsx", "xls"],
            key="wrc_upload",
            label_visibility="collapsed",
        )
        use_demo = st.checkbox(
            "No file yet? Load built-in synthetic demo data",
            key="wrc_demo_flag",
        )

    df = None
    if uploaded is not None:
        try:
            if uploaded.name.lower().endswith((".xlsx", ".xls")):
                df = pd.read_excel(uploaded)
            else:
                df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            return None
    elif use_demo:
        t = np.linspace(0, 48, 60)
        h = 10 + 250 * (1 - np.exp(-t / 10))
        df = pd.DataFrame({
            "time": t,
            "h": h,
            "theta1": 0.05 + 0.40 / (1 + (0.02 * h) ** 1.5),
            "theta2": 0.04 + 0.36 / (1 + (0.03 * h) ** 1.4),
            "theta3": 0.06 + 0.44 / (1 + (0.015 * h) ** 1.6),
        })
    else:
        return None

    errors, theta_cols = _validate(df)
    if errors:
        st.error("**Column problem detected** — please fix the file:")
        for e in errors:
            st.markdown(f"- {e}")
        if st.button("📋 Open format guide"):
            _show_format_guide()
        return None

    # ── Display name mapping (rename treatments without changing internal keys) ──
    if "wrc_display_names" not in st.session_state:
        st.session_state.wrc_display_names = {}
    display_names = {}
    for col in theta_cols:
        display_names[col] = st.session_state.wrc_display_names.get(col, col)

    st.markdown("#### Uploaded data preview")
    badge_cols = st.columns(min(len(theta_cols) + 2, 6))
    badge_cols[0].success("`time` ✓")
    badge_cols[1].success("`h` ✓")
    for i, col in enumerate(theta_cols):
        badge_cols[(i + 2) % 6].success(f"`{col}` ✓")

    # Editable display-name inputs
    with st.expander("✏️ Rename treatments (display names only — model unchanged)", expanded=False):
        new_names = {}
        for col in theta_cols:
            new_names[col] = st.text_input(
                f"Display name for `{col}`",
                value=display_names[col],
                key=f"wrc_dn_{col}",
            )
        for col, new_name in new_names.items():
            clean = new_name.strip() or col
            st.session_state.wrc_display_names[col] = clean
            display_names[col] = clean

    st.dataframe(df.head(10), use_container_width=True, hide_index=True)
    st.caption(
        f"Showing first 10 of {len(df)} rows · "
        f"{len(theta_cols)} treatment column(s): {', '.join(theta_cols)}"
    )

    time = pd.to_numeric(df["time"], errors="coerce").to_numpy(dtype=float)
    h_obs = pd.to_numeric(df["h"], errors="coerce").to_numpy(dtype=float)

    treatments = {}
    for idx, col in enumerate(theta_cols):
        theta_vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        params, _ = fit_vg_retention(h_obs, theta_vals)
        theta_r, theta_s, alpha, n = params
        treatments[col] = {
            "theta": theta_vals,
            "theta_r": float(theta_r),
            "theta_s": float(theta_s),
            "alpha": float(alpha),
            "n": float(n),
            "color": TREATMENT_COLORS[idx % len(TREATMENT_COLORS)],
            "display_name": display_names.get(col, col),
        }

    st.markdown("#### Fitted van Genuchten parameters")
    param_df = pd.DataFrame({
        "Treatment": [treatments[c]["display_name"] for c in treatments],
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

    return {
        "time": time,
        "h_obs": h_obs,
        "treatments": treatments,
        "display_names": display_names,
    }