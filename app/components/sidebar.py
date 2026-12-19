import streamlit as st


def _rebalance(changed: str):
    ss = st.session_state
    locked = ss["tex_lock"]
    if changed == locked:
        return
    pair = [k for k in ("sand", "silt", "clay") if k != locked]
    partner = pair[0] if pair[1] == changed else pair[1]
    ss[f"tex_{partner}"] = 100.0 - ss[f"tex_{locked}"] - ss[f"tex_{changed}"]


def render_sidebar(brand, logo):
    if "tex_sand" not in st.session_state:
        st.session_state.tex_sand = 40.0
        st.session_state.tex_silt = 40.0
        st.session_state.tex_clay = 20.0
    if "tex_lock" not in st.session_state:
        st.session_state.tex_lock = "clay"
    if "nav_page_pills" not in st.session_state:
        st.session_state.nav_page_pills = "🏠 Dashboard"

    with st.sidebar:
        # ── Brand block at top of sidebar ────────────────────
        if logo is not None:
            st.image(logo, width=110)
        st.markdown(f"### {brand['app_name']}")
        st.caption(brand["tagline"])
        st.divider()

        # ── Navigation right after brand ─────────────────────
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

        # ── Soil properties ──────────────────────────────────
        st.header("Soil Properties")

        st.markdown("**Texture (sum = 100%)**")
        st.selectbox(
            "Lock which fraction?",
            options=["sand", "silt", "clay"],
            key="tex_lock",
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

        bd = st.slider("Bulk Density (g/cm³)", 0.8, 2.0, 1.4, 0.01)
        wc = st.slider("Water Content (%)", 0.0, 60.0, 25.0)

        st.markdown("**Optional static properties**")
        om_unknown = st.checkbox("Organic Matter unknown", key="om_unknown")
        om = None if om_unknown else st.slider("Organic Matter (%)", 0.0, 10.0, 2.0, 0.1)

        ph_unknown = st.checkbox("pH unknown", key="ph_unknown")
        ph = None if ph_unknown else st.slider("pH", 3.0, 10.0, 7.0, 0.1)

        ec_unknown = st.checkbox("EC unknown", key="ec_unknown")
        ec = None if ec_unknown else st.slider("EC (dS/m)", 0.0, 20.0, 1.0, 0.1)

        st.caption(
            "ℹ️ pH, EC, OM, BD, and WC are static sample properties — "
            "enter them here. Time-series uploads only need `time`, `h`, and `theta*`."
        )

        st.divider()
        confidence = st.selectbox("Prediction Interval", [0.90, 0.95, 0.99], index=1)

    inputs = {
        "sand": st.session_state.tex_sand,
        "silt": st.session_state.tex_silt,
        "clay": st.session_state.tex_clay,
        "bd": bd,
        "om": om,
        "ph": ph,
        "ec": ec,
        "wc": wc,
    }
    return inputs, confidence, page