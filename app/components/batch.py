import io
import re
import numpy as np
import pandas as pd
import streamlit as st

FEATURE_ORDER = ["sand", "silt", "clay", "bd", "om", "ph", "ec", "wc"]


def _make_batch_template(n_samples: int = 3) -> bytes:
    df = pd.DataFrame({
        "sample": ["S1", "S2", "S3"][:n_samples],
        "sand":   [65.0, 40.0, 20.0][:n_samples],
        "silt":   [25.0, 40.0, 40.0][:n_samples],
        "clay":   [10.0, 20.0, 40.0][:n_samples],
        "bd":     [1.55, 1.40, 1.25][:n_samples],
        "wc":     [18.0, 25.0, 34.0][:n_samples],
        "om":     [1.2, 2.1, 3.8][:n_samples],
        "ph":     [7.1, 6.8, 6.2][:n_samples],
        "ec":     [0.8, 1.2, 2.4][:n_samples],
    })
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _make_batch_sample_unknown_optional() -> bytes:
    df = pd.DataFrame({
        "sample": ["S1", "S2_unknown_chem"],
        "sand":   [70.0, 35.0],
        "silt":   [20.0, 45.0],
        "clay":   [10.0, 20.0],
        "bd":     [1.58, 1.36],
        "wc":     [16.0, 28.0],
        "om":     [1.0, None],
        "ph":     [7.0, None],
        "ec":     [0.9, None],
    })
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def detect_sample_col(df: pd.DataFrame):
    for c in df.columns:
        if str(c).strip().lower() in ("sample", "sample_id", "id", "name"):
            return c
    return None


@st.dialog("Batch Samples — CSV Format Guide", width="large")
def _show_batch_guide():
    st.markdown(
        "Upload **multiple soil samples** in one file to predict Ksat, view individual "
        "K(h) curves, and generate one 3D texture-surface plot per sample."
    )
    st.info(
        "**Static properties belong in this file** (`sand, silt, clay, bd, wc`, plus "
        "optional `om, ph, ec`). Leave optional cells **blank** if unknown for a sample — "
        "the app will automatically exclude them for that sample.\n\n"
        "**Linking to time-series WRC:** Name your time-series treatment columns "
        "`theta_<sample>` (e.g. `theta_S1`, `theta_S2`) or `theta1`, `theta2`, ... "
        "to match the order of rows in this batch file."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            "<div style='background:#2E86AB15;border-left:4px solid #2E86AB;"
            "padding:10px 12px;border-radius:6px;'>"
            "<div style='font-weight:700;color:#2E86AB;'>sample</div>"
            "<div style='font-size:0.82rem;color:#444;'>Optional ID / name "
            "(e.g. S1, Plot-A)</div></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            "<div style='background:#A23B7215;border-left:4px solid #A23B72;"
            "padding:10px 12px;border-radius:6px;'>"
            "<div style='font-weight:700;color:#A23B72;'>Required</div>"
            "<div style='font-size:0.82rem;color:#444;'>sand, silt, clay, bd, wc "
            "(sand+silt+clay = 100)</div></div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            "<div style='background:#F18F0115;border-left:4px solid #F18F01;"
            "padding:10px 12px;border-radius:6px;'>"
            "<div style='font-weight:700;color:#B26A00;'>Optional</div>"
            "<div style='font-size:0.82rem;color:#444;'>om (%), ph, ec (dS/m)</div></div>",
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            "<div style='background:#6BAA7515;border-left:4px solid #6BAA75;"
            "padding:10px 12px;border-radius:6px;'>"
            "<div style='font-weight:700;color:#3B6E45;'>Units</div>"
            "<div style='font-size:0.82rem;color:#444;'>BD: g/cm³ · WC: % · "
            "OM: % · EC: dS/m</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown(" ")
    st.markdown("**Example**")
    example = pd.DataFrame({
        "sample": ["S1", "S2", "S3"],
        "sand":   [65.0, 40.0, 20.0],
        "silt":   [25.0, 40.0, 40.0],
        "clay":   [10.0, 20.0, 40.0],
        "bd":     [1.55, 1.40, 1.25],
        "wc":     [18.0, 25.0, 34.0],
        "om":     [1.2, 2.1, 3.8],
        "ph":     [7.1, 6.8, 6.2],
        "ec":     [0.8, 1.2, 2.4],
    })
    st.dataframe(example, use_container_width=True, hide_index=True)

    with st.expander("Rules & validation checks", expanded=True):
        st.markdown(
            """
            - **Required columns**: `sand`, `silt`, `clay`, `bd`, `wc`.
            - **Optional columns**: `sample` (label), `om`, `ph`, `ec` (leave blank if unknown).
            - **Texture rule**: `sand + silt + clay` must sum to **100** (tolerance ±1%).
            - **Per-row exclusion**: If a row has blank `om`, `ph`, or `ec`, that feature is
              automatically excluded when predicting that specific sample.
            - **Minimum data**: at least 20 training rows must exist with the active features;
              otherwise the app warns instead of silently imputing.
            - **Do not put time-series `theta` here** — upload time-series data in the
              *Water Retention Curve* section below.
            - **Correlating treatments**: Name WRC columns `theta_S1` (matching `sample`)
              or `theta1`, `theta2`, ... (positional match).
            """
        )

    st.divider()
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="⬇️ Download batch template (CSV)",
            data=_make_batch_template(3),
            file_name="batch_samples_template.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="⬇️ Download sample with unknown OM/pH/EC",
            data=_make_batch_sample_unknown_optional(),
            file_name="batch_samples_unknown_optional.csv",
            mime="text/csv",
            use_container_width=True,
        )


def render_batch_uploader():
    with st.container(border=True):
        col_title, col_btn = st.columns([4, 1])
        with col_title:
            st.markdown("### 📦 Batch Samples (Optional)")
            st.caption(
                "Upload multiple soil samples at once (`sample, sand, silt, clay, bd, wc` + "
                "optional `om, ph, ec`). Leave optional cells blank if unknown."
            )
        with col_btn:
            if st.button("ⓘ Batch format guide", use_container_width=True, key="batch_guide_btn"):
                _show_batch_guide()

        up = st.file_uploader(
            "Drop a batch CSV or Excel file",
            type=["csv", "xlsx", "xls"],
            key="batch_upload",
            label_visibility="collapsed",
        )

        if up is None:
            return None

        try:
            if up.name.lower().endswith((".xlsx", ".xls")):
                df = pd.read_excel(up)
            else:
                df = pd.read_csv(up)
        except Exception as e:
            st.error(f"Could not read batch file: {e}")
            return None

        df.columns = [str(c).strip().lower() for c in df.columns]
        sample_col = detect_sample_col(df)

        required_base = ["sand", "silt", "clay", "bd", "wc"]
        missing_base = [c for c in required_base if c not in df.columns]
        if missing_base:
            st.error(
                f"Batch file is missing required column(s): **{', '.join(missing_base)}**. "
                "Click **ⓘ Batch format guide** for the exact schema."
            )
            if st.button("Open batch format guide", key="batch_guide_err"):
                _show_batch_guide()
            return None

        tex = df[["sand", "silt", "clay"]].apply(pd.to_numeric, errors="coerce")
        complete_tex = tex.notna().all(axis=1)
        if complete_tex.any():
            sums = tex.loc[complete_tex].sum(axis=1)
            bad = (sums < 99.0) | (sums > 101.0)
            if bad.any():
                st.warning(
                    f"{int(bad.sum())} sample(s) have `sand + silt + clay` outside [99, 101]. "
                    "Check texture percentages."
                )

        detected_optional = [c for c in ("om", "ph", "ec") if c in df.columns]
        total_badges = len(required_base) + len(detected_optional) + (1 if sample_col else 0)
        badges = st.columns(min(total_badges, 8))
        idx = 0
        if sample_col:
            badges[idx % len(badges)].success(f"`{sample_col}` ✓")
            idx += 1
        for c in required_base:
            badges[idx % len(badges)].success(f"`{c}` ✓")
            idx += 1
        for c in detected_optional:
            badges[idx % len(badges)].info(f"`{c}` (opt)")
            idx += 1

        st.dataframe(df.head(10), use_container_width=True, hide_index=True)
        st.caption(f"Showing first 10 of {len(df)} batch row(s).")

        samples = []
        for i, row in df.iterrows():
            name = str(row[sample_col]) if sample_col else f"Sample {i+1}"
            feats = {}
            for f in FEATURE_ORDER:
                if f in df.columns and pd.notna(row[f]):
                    feats[f] = float(row[f])
                else:
                    feats[f] = None
            samples.append({"name": name, "features": feats})

        return samples


def match_samples_to_wrc(batch_samples, wrc_data):
    if not batch_samples or not wrc_data:
        return batch_samples or []

    treatments = wrc_data["treatments"]
    display_names = wrc_data.get("display_names", {})
    treatment_keys = list(treatments.keys())

    def _norm(s: str) -> str:
        s = str(s).strip().lower()
        s = re.sub(r"^theta[_\-\s]*", "", s)
        s = re.sub(r"[^a-z0-9]", "", s)
        return s

    norm_to_key = {}
    for k in treatment_keys:
        norm_to_key[_norm(k)] = k
        dn = display_names.get(k, k)
        norm_to_key[_norm(dn)] = k

    matched = []
    for idx, sample in enumerate(batch_samples):
        sname = sample["name"]
        norm_sname = _norm(sname)

        matched_key = None
        if sname in treatments:
            matched_key = sname
        elif norm_sname in norm_to_key:
            matched_key = norm_to_key[norm_sname]
        elif idx < len(treatment_keys):
            matched_key = treatment_keys[idx]

        sample_copy = dict(sample)
        sample_copy["treatment_key"] = matched_key
        sample_copy["treatment"] = treatments.get(matched_key) if matched_key else None
        sample_copy["treatment_display"] = (
            treatments[matched_key].get("display_name", matched_key)
            if matched_key else None
        )
        matched.append(sample_copy)

    return matched