import json
import os
import sys

import streamlit as st


def _rebalance(changed: str):
    ss = st.session_state
    locked = ss["tex_lock"]
    if changed == locked:
        return
    pair = [k for k in ("sand", "silt", "clay") if k != locked]
    partner = pair[0] if pair[1] == changed else pair[1]
    remainder = 100.0 - ss[f"tex_{locked}"] - ss[f"tex_{changed}"]
    ss[f"tex_{partner}"] = max(0.0, remainder)


def _reset_free_sliders_when_lock_changes():
    ss = st.session_state
    locked = ss["tex_lock"]
    max_free = 100.0 - ss[f"tex_{locked}"]
    free = [k for k in ("sand", "silt", "clay") if k != locked]
    for k in free:
        if ss[f"tex_{k}"] > max_free:
            ss[f"tex_{k}"] = max_free
    total_free = sum(ss[f"tex_{k}"] for k in free)
    if total_free > max_free and total_free > 0:
        scale = max_free / total_free
        for k in free:
            ss[f"tex_{k}"] = ss[f"tex_{k}"] * scale


def _render_version_picker(project_root):
    """Render the Model Version picker. Returns the chosen version ID
    ('__current__' for the default models/ load)."""
    selected_version = "__current__"
    st.markdown("#### Model Version")
    try:
        proj = project_root
        src = os.path.join(proj, "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        from soil_hydraulics.registry import (
            list_versions, get_active_version, set_active_version,
        )

        models_dir = os.path.join(proj, "models")
        versions = list_versions(models_dir)
        if not versions:
            st.caption(
                "No versioned snapshots yet. Run `python train_data.py` "
                "to create one."
            )
            return selected_version

        active = get_active_version(models_dir)
        active_id = active["version_id"] if active else None

        options = ["__current__"] + [v["version_id"] for v in versions]
        labels = {"__current__": "Current (models/)"}
        for v in versions:
            lbl = v.get("label") or v["version_id"]
            r2 = (v.get("metrics") or {}).get("r2")
            r2_str = f" · R²={r2:.3f}" if isinstance(r2, (int, float)) else ""
            labels[v["version_id"]] = f"{v['version_id']} — {lbl}{r2_str}"

        if "selected_version_id" not in st.session_state:
            st.session_state.selected_version_id = (
                active_id if active_id else "__current__"
            )
        if st.session_state.selected_version_id not in options:
            st.session_state.selected_version_id = "__current__"

        selected_version = st.selectbox(
            "Active model version",
            options=options,
            format_func=lambda x: labels.get(x, x),
            index=options.index(st.session_state.selected_version_id),
            key="selected_version_id",
            help=(
                "Pick a previously registered model snapshot. "
                "'Current' uses models/ensemble.pkl."
            ),
        )
        if selected_version != "__current__":
            if active_id != selected_version:
                set_active_version(selected_version, models_dir)
        st.caption(
            f"Active: `{selected_version}` "
            + (f"· registered label: {labels.get(selected_version, '')}"
               if selected_version != "__current__" else "")
        )
    except Exception as e:
        st.caption(f"Registry unavailable: {e}")
    return selected_version


def _render_dataset_reference(project_root):
    """
    Render a Dataset Reference block from manifest.json.

    Shows the data source, DOI, row count, feature list, and SHA-256
    hashes of the training arrays. These hashes are the reproducibility
    receipt: anyone who recreates the CSV from SoilKsatDB + the mapping
    script can compute the same hashes and confirm they match.
    """
    manifest_path = os.path.join(project_root, "models", "manifest.json")
    if not os.path.exists(manifest_path):
        st.markdown("#### Dataset Reference")
        st.caption(
            "No `models/manifest.json` yet. Run `python train_data.py` "
            "to create one."
        )
        return
    try:
        with open(manifest_path, "r") as f:
            man = json.load(f)
    except Exception as e:
        st.markdown("#### Dataset Reference")
        st.caption(f"Could not read manifest: {e}")
        return

    d = man.get("dataset", {}) or {}
    extra = man.get("extra", {}) or {}

    st.markdown("#### Dataset Reference")
    st.markdown(
        "**Source:** SoilKsatDB — Gupta et al. (2021), *Earth System Science Data*  \n"
        "**Zenodo DOI:** `10.5281/zenodo.3752721`"
    )

    n_rows = d.get("n_rows", "—")
    n_features = d.get("n_features", "—")
    features = d.get("feature_names", []) or []

    st.markdown(
        f"**Rows:** {n_rows}  \n"
        f"**Features ({n_features}):** {', '.join(features) if features else '—'}"
    )

    x_hash = d.get("X_hash", "—")
    y_hash = d.get("y_hash", "—")
    st.markdown(
        "**Training-data fingerprints (SHA-256, first 16 hex):**  \n"
        f"`X_hash: {x_hash}`  \n"
        f"`y_hash: {y_hash}`"
    )

    target = extra.get("target_column")
    data_path = extra.get("data_path")
    if target or data_path:
        st.caption(
            (f"Target column: `{target}`  ·  " if target else "")
            + (f"Local CSV: `{data_path}`" if data_path else "")
        )

    with st.expander("How to verify these hashes", expanded=False):
        st.markdown(
            "1. Download **SoilKsatDB** from Zenodo (DOI above).  \n"
            "2. Extract `sol_ksat.pnts_horizons.csv.gz`.  \n"
            "3. Run the project's mapping script to produce "
            "`data/my_soil_data.csv` with the feature columns shown above.  \n"
            "4. Compute the SHA-256 of the contiguous `X` and `y` arrays "
            "(first 16 hex chars) — they should match the hashes shown here.  \n"
            "5. If they match, the model in this app was trained on the same "
            "rows; if they differ, the CSV was regenerated from a different "
            "SoilKsatDB revision or with a different mapping."
        )


def render_sidebar(brand, logo):
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    if "tex_sand" not in st.session_state:
        st.session_state.tex_sand = 40.0
        st.session_state.tex_silt = 40.0
        st.session_state.tex_clay = 20.0
    if "tex_lock" not in st.session_state:
        st.session_state.tex_lock = "clay"
    if "nav_page_pills" not in st.session_state:
        st.session_state.nav_page_pills = "🏠 Dashboard"

    with st.sidebar:
        # ── Brand block ──────────────────────────────────────
        if logo is not None:
            st.image(logo, width=110)
        st.markdown(f"### {brand['app_name']}")
        st.caption(brand["tagline"])
        st.divider()

        # ── Navigation ───────────────────────────────────────
        st.markdown("#### Navigation")
        page = st.pills(
            "Page",
            options=["🏠 Dashboard", "⚙️ Settings"],
            selection_mode="single",
            default=st.session_state.nav_page_pills,
            key="nav_page_pills",
            label_visibility="collapsed",
        )
        if page is None:
            page = "🏠 Dashboard"

        st.divider()

        # ── Model Version picker ─────────────────────────────
        selected_version = _render_version_picker(project_root)

        st.divider()

        # ── Dataset Reference ────────────────────────────────
        _render_dataset_reference(project_root)

        st.divider()

        # ── Soil Properties ──────────────────────────────────
        st.header("Soil Properties")

        st.markdown("**Texture (sum = 100%)**")
        st.selectbox(
            "Lock which fraction?",
            options=["sand", "silt", "clay"],
            key="tex_lock",
            on_change=_reset_free_sliders_when_lock_changes,
            help="The locked fraction stays fixed; the other two share the remainder.",
        )
        locked = st.session_state.tex_lock

        st.slider(
            f"{locked.capitalize()} (%) [locked]",
            0.0, 100.0, step=1.0,
            key=f"tex_{locked}",
            disabled=True,
        )

        free = [k for k in ("sand", "silt", "clay") if k != locked]
        max_free = 100.0 - st.session_state[f"tex_{locked}"]
        for k in free:
            st.slider(
                f"{k.capitalize()} (%)",
                0.0, max_free, step=1.0,
                key=f"tex_{k}",
                on_change=_rebalance,
                args=(k,),
            )

        total = (
            st.session_state.tex_sand
            + st.session_state.tex_silt
            + st.session_state.tex_clay
        )
        st.caption(f"Total: {total:.0f}%  ·  locked: {locked}")

        st.divider()

        bd = st.slider(
            "Bulk Density (g/cm³)", 0.8, 2.0, 1.4, 0.01,
            key="soil_bd",
        )

        st.markdown("**Optional static properties**")
        om_unknown = st.checkbox("Organic Matter unknown", key="om_unknown")
        om = None if om_unknown else st.slider(
            "Organic Matter (%)", 0.0, 10.0, 2.0, 0.1,
            key="soil_om",
        )

        ph_unknown = st.checkbox("pH unknown", key="ph_unknown")
        ph = None if ph_unknown else st.slider(
            "pH", 3.0, 10.0, 7.0, 0.1,
            key="soil_ph",
        )

        st.caption(
            "ℹ️ pH, OM, and BD are static sample properties — "
            "enter them here. Time-series uploads only need `time`, `h`, and `theta*`."
        )

        st.divider()
        confidence = st.selectbox(
            "Prediction Interval", [0.90, 0.95, 0.99], index=1,
            key="soil_confidence",
        )

    inputs = {
        "sand": st.session_state.tex_sand,
        "silt": st.session_state.tex_silt,
        "clay": st.session_state.tex_clay,
        "bd": bd,
        "om": om,
        "ph": ph,
    }
    return inputs, confidence, page, selected_version