import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from soil_hydraulics.transport import (
    retardation_factor,
    adr_1d_analytic,
    plume_length,
    travel_time,
    attachment_factor,
    particle_transport_1d,
    is_particulate_phase,
    is_napl_phase,
    phase_advisory,
)
from soil_hydraulics.contaminants import (
    BUILTIN_CONTAMINANTS,
    parse_contaminant_csv,
    merge_contaminants,
    contaminant_template_csv,
    CONTAMINANT_CSV_COLUMNS,
)


# ─────────────────────────────────────────────────────────────
# Reserved for future 3D plume surface; keeps imports stable.
# ─────────────────────────────────────────────────────────────
def _make_transport_fig(*args, **kwargs):
    raise NotImplementedError("3D plume surface not implemented yet")


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def _dispersion(v, dispersivity_cm=0.1, diffusion_cm2_h=1.0):
    return dispersivity_cm * v + diffusion_cm2_h


def _safe_float(val, default=0.0):
    try:
        if val is None:
            return default
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return default
        return f
    except (TypeError, ValueError):
        return default


def _make_breakthrough_fig(t, c_mid, c_lo, c_hi, distance, contam, confidence,
                           obs_t=None, obs_c=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=c_hi, mode="lines",
        line=dict(color="rgba(128,128,128,0.4)", width=0.5),
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=t, y=c_lo, mode="lines",
        fill="tonexty",
        fillcolor="rgba(128,128,128,0.25)",
        line=dict(color="rgba(128,128,128,0.4)", width=0.5),
        name=f"{int(confidence*100)}% PI",
    ))
    fig.add_trace(go.Scatter(
        x=t, y=c_mid, mode="lines",
        line=dict(color="#000000", width=2),
        name="C(t) predicted",
    ))
    if obs_t is not None and obs_c is not None and len(obs_t):
        fig.add_trace(go.Scatter(
            x=obs_t, y=obs_c, mode="markers",
            marker=dict(color="#C73E1D", size=8, symbol="diamond",
                        line=dict(width=0.8, color="white")),
            name="Observed",
        ))
    fig.update_xaxes(title="Time (h)")
    fig.update_yaxes(title=f"Concentration at x = {distance:.0f} cm")
    fig.update_layout(
        title=f"Breakthrough curve — {contam}",
        hovermode="x unified",
        height=380,
        margin=dict(l=50, r=20, t=45, b=45),
        legend=dict(font=dict(size=9)),
    )
    return fig


def _make_profile_fig(x_grid, c_t_mid, c_t_lo, c_t_hi, t_eval, contam,
                      confidence, obs_x=None, obs_c=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_grid, y=c_t_hi, mode="lines",
        line=dict(color="rgba(128,128,128,0.4)", width=0.5),
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=x_grid, y=c_t_lo, mode="lines",
        fill="tonexty",
        fillcolor="rgba(128,128,128,0.25)",
        line=dict(color="rgba(128,128,128,0.4)", width=0.5),
        name=f"{int(confidence*100)}% PI",
    ))
    fig.add_trace(go.Scatter(
        x=x_grid, y=c_t_mid, mode="lines",
        line=dict(color="#000000", width=2),
        name="C(x) predicted",
    ))
    if obs_x is not None and obs_c is not None and len(obs_x):
        fig.add_trace(go.Scatter(
            x=obs_x, y=obs_c, mode="markers",
            marker=dict(color="#C73E1D", size=8, symbol="diamond",
                        line=dict(width=0.8, color="white")),
            name="Observed",
        ))
    fig.update_xaxes(title="Distance x (cm)")
    fig.update_yaxes(title="Concentration")
    fig.update_layout(
        title=f"Concentration profile at t = {t_eval:.0f} h — {contam}",
        hovermode="x unified",
        height=380,
        margin=dict(l=50, r=20, t=45, b=45),
        legend=dict(font=dict(size=9)),
    )
    return fig


def _make_plume_3d_fig(x_grid, t_grid, C_surface, contam):
    fig = go.Figure(go.Surface(
        z=C_surface,
        x=x_grid,
        y=t_grid,
        colorscale="Viridis",
        colorbar=dict(title="C"),
        contours=dict(z=dict(show=True, project_z=True, usecolormap=True)),
    ))
    fig.update_layout(
        title=f"Plume surface C(x, t) — {contam}",
        scene=dict(
            xaxis_title="Distance x (cm)",
            yaxis_title="Time (h)",
            zaxis_title="Concentration",
        ),
        height=460,
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


# ─────────────────────────────────────────────────────────────
# Upload parsers
# ─────────────────────────────────────────────────────────────
def _parse_breakthrough_csv(file) -> pd.DataFrame:
    """
    Expected columns: time, distance, concentration.
    Optional: sample (grouping label).
    """
    df = pd.read_csv(file)
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"time", "distance", "concentration"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Breakthrough CSV missing column(s): {sorted(missing)}. "
            "Expected: time, distance, concentration [, sample]"
        )
    for col in ("time", "distance", "concentration"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["time", "distance", "concentration"])
    if df.empty:
        raise ValueError("Breakthrough CSV has no valid numeric rows.")
    if "sample" not in df.columns:
        df["sample"] = "sample"
    df["sample"] = df["sample"].astype(str)
    return df


def _breakthrough_template_csv() -> bytes:
    t = np.array([0, 24, 48, 72, 96, 120, 168, 240, 336, 480, 720])
    c = 10.0 / (1.0 + np.exp(-(t - 120) / 40.0))  # logistic-ish
    df = pd.DataFrame({
        "time": t,
        "distance": 500.0,
        "concentration": np.round(c, 3),
        "sample": "example",
    })
    return df.to_csv(index=False).encode("utf-8")


# ─────────────────────────────────────────────────────────────
# Upload UI
# ─────────────────────────────────────────────────────────────
def _render_uploaders():
    """Render both upload blocks. Returns (custom_contams, bt_df)."""
    custom_contams = {}
    bt_df = None

    with st.expander("📤 Upload contaminant property table (optional)", expanded=False):
        st.caption(
            "CSV columns: **name, kd** (required); optional **half_life_h, note, "
            "phase, particle_radius_um, attachment_k**. "
            "`phase` can be `dissolved`, `LNAPL`, `DNAPL`, `solid`, `microplastic`, "
            "or `nanoparticle`. Uploaded names are added to / override the built-in list."
        )
        c_up1, c_up2 = st.columns([3, 1])
        with c_up1:
            contam_file = st.file_uploader(
                "Contaminant properties CSV",
                type=["csv"],
                key="tr_contam_upload",
                label_visibility="collapsed",
            )
        with c_up2:
            st.download_button(
                "⬇️ Template",
                data=contaminant_template_csv(),
                file_name="contaminant_template.csv",
                mime="text/csv",
                key="tr_contam_tpl",
                use_container_width=True,
            )

        if contam_file is not None:
            try:
                custom_contams = parse_contaminant_csv(contam_file)
                st.success(
                    f"Loaded {len(custom_contams)} custom contaminant(s): "
                    + ", ".join(list(custom_contams.keys())[:6])
                    + (" …" if len(custom_contams) > 6 else "")
                )
            except Exception as e:
                st.error(f"Could not parse contaminant CSV: {e}")

    with st.expander("📤 Upload observed breakthrough data (optional)", expanded=False):
        st.caption(
            "CSV columns: **time, distance, concentration** "
            "(optional **sample** to group rows). "
            "Rows matching the selected distance are overlaid on the breakthrough "
            "curve; rows matching the selected time are overlaid on the profile."
        )
        c_up3, c_up4 = st.columns([3, 1])
        with c_up3:
            bt_file = st.file_uploader(
                "Breakthrough observations CSV",
                type=["csv"],
                key="tr_bt_upload",
                label_visibility="collapsed",
            )
        with c_up4:
            st.download_button(
                "⬇️ Template",
                data=_breakthrough_template_csv(),
                file_name="breakthrough_template.csv",
                mime="text/csv",
                key="tr_bt_tpl",
                use_container_width=True,
            )

        if bt_file is not None:
            try:
                bt_df = _parse_breakthrough_csv(bt_file)
                st.success(
                    f"Loaded {len(bt_df)} observation(s) across "
                    f"{bt_df['sample'].nunique()} sample(s)."
                )
            except Exception as e:
                st.error(f"Could not parse breakthrough CSV: {e}")

    return custom_contams, bt_df


# ─────────────────────────────────────────────────────────────
# Main component
# ─────────────────────────────────────────────────────────────
def render_transport_section(pred_ksat, lo_ksat, hi_ksat, inputs, confidence):
    """
    Render the Contaminant Fate & Transport UI and return state dict.

    Parameters
    ----------
    pred_ksat : float
        Predicted saturated hydraulic conductivity (cm/h).
    lo_ksat, hi_ksat : float
        Lower / upper PI bounds on Ksat (cm/h).
    inputs : dict
        Sidebar soil inputs (must contain 'bd').
    confidence : float
        PI confidence level (e.g. 0.95).
    """
    # ── Uploaders first (they can change the contaminant list) ─
    custom_contams, bt_df = _render_uploaders()

    contaminant_db = merge_contaminants(BUILTIN_CONTAMINANTS, custom_contams)
    contaminant_names = list(contaminant_db.keys())

    st.markdown("##### Contaminant & Flow Parameters")

    c1, c2 = st.columns(2)
    with c1:
        contam = st.selectbox(
            "Contaminant",
            contaminant_names,
            key="tr_contam",
            help="Custom entries uploaded above appear at the top/bottom of this list.",
        )
        props = contaminant_db[contam]
        if props.get("note"):
            st.caption(f"ℹ️ {props['note']}")

        # ── Phase advisory ─────────────────────────────────
        phase = props.get("phase", "dissolved")
        if phase != "dissolved":
            st.warning(phase_advisory(phase))

    with c2:
        kd_override = st.checkbox("Override Kd", value=False, key="tr_kd_override")
        kd_default = _safe_float(props.get("kd", 0.0), 0.0)
        kd = st.number_input(
            "Kd (cm³/g)",
            min_value=0.0,
            max_value=500.0,
            value=kd_default if not kd_override else 1.0,
            step=0.1,
            disabled=not kd_override,
            key="tr_kd",
            help="Linear sorption coefficient. Disabled unless override is checked.",
        )

    c3, c4 = st.columns(2)
    with c3:
        porosity = st.slider(
            "Porosity (–)", 0.25, 0.60, 0.40, 0.01, key="tr_porosity"
        )
        gradient = st.slider(
            "Hydraulic gradient (–)", 0.001, 0.05, 0.01, 0.001, key="tr_gradient"
        )
    with c4:
        distance = st.slider(
            "Observation distance (cm)", 10.0, 5000.0, 500.0, 10.0,
            key="tr_distance",
        )
        c0 = st.number_input(
            "Source concentration C0", 0.1, 1000.0, 10.0, step=0.1,
            key="tr_c0",
        )

    t_max = st.slider(
        "Simulation time (h)", 24.0, 8760.0, 720.0, 24.0, key="tr_tmax"
    )

    # ── Derived quantities ───────────────────────────────────
    bd = _safe_float(inputs.get("bd", 1.4), 1.4)
    v_mid = max(_safe_float(pred_ksat, 1e-6), 1e-6) * gradient / porosity
    v_lo = max(_safe_float(lo_ksat, 1e-6), 1e-6) * gradient / porosity
    v_hi = max(_safe_float(hi_ksat, 1e-6), 1e-6) * gradient / porosity

    phase = props.get("phase", "dissolved")
    particulate = is_particulate_phase(phase)
    napl = is_napl_phase(phase)

    if particulate:
        # Colloid-facilitated transport: R from attachment
        attach_k = _safe_float(props.get("attachment_k", 0.0), 0.0)
        R = attachment_factor(attach_k)
        particle_radius_um = props.get("particle_radius_um")
        R_mechanism = f"attachment (k_att={attach_k:.3f} 1/h)"
    else:
        # Dissolved solute (and NAPL screening): linear Kd
        R = max(retardation_factor(kd, bd, porosity), 1.0)
        particle_radius_um = None
        R_mechanism = f"linear sorption (Kd={kd:.2f} cm³/g)"

    half_life = _safe_float(props.get("half_life_h"), 0.0)
    lam = (np.log(2) / half_life) if half_life > 0 else 0.0

    D_mid = _dispersion(v_mid)
    D_lo = _dispersion(v_lo)
    D_hi = _dispersion(v_hi)

    # ── Breakthrough curves at observation distance ──────────
    t = np.linspace(1e-3, t_max, 300)
    if particulate:
        C_mid, _ = particle_transport_1d(
            distance, t, v_mid, D_mid,
            attachment_k=attach_k, lam=lam, c0=c0,
        )
        C_lo, _ = particle_transport_1d(
            distance, t, v_lo, D_lo,
            attachment_k=attach_k, lam=lam, c0=c0,
        )
        C_hi, _ = particle_transport_1d(
            distance, t, v_hi, D_hi,
            attachment_k=attach_k, lam=lam, c0=c0,
        )
    else:
        C_mid = adr_1d_analytic(distance, t, v_mid, D_mid, R, lam, c0)
        C_lo = adr_1d_analytic(distance, t, v_lo, D_lo, R, lam, c0)
        C_hi = adr_1d_analytic(distance, t, v_hi, D_hi, R, lam, c0)

    # ── Match observed breakthrough rows ─────────────────────
    obs_bt_t = obs_bt_c = None
    obs_profile_x = obs_profile_c = None
    bt_metrics = None

    if bt_df is not None and not bt_df.empty:
        tol_x = max(1.0, 0.05 * distance)
        bt_slice = bt_df[np.abs(bt_df["distance"] - distance) <= tol_x]
        if not bt_slice.empty:
            sample_choice = st.selectbox(
                "Overlay sample (breakthrough)",
                ["All"] + sorted(bt_slice["sample"].unique().tolist()),
                key="tr_bt_sample",
            )
            if sample_choice != "All":
                bt_slice = bt_slice[bt_slice["sample"] == sample_choice]
            obs_bt_t = bt_slice["time"].to_numpy()
            obs_bt_c = bt_slice["concentration"].to_numpy()

            if particulate:
                pred_at_obs, _ = particle_transport_1d(
                    distance, np.maximum(obs_bt_t, 1e-3),
                    v_mid, D_mid, attachment_k=attach_k, lam=lam, c0=c0,
                )
                lo_at_obs, _ = particle_transport_1d(
                    distance, np.maximum(obs_bt_t, 1e-3),
                    v_lo, D_lo, attachment_k=attach_k, lam=lam, c0=c0,
                )
                hi_at_obs, _ = particle_transport_1d(
                    distance, np.maximum(obs_bt_t, 1e-3),
                    v_hi, D_hi, attachment_k=attach_k, lam=lam, c0=c0,
                )
            else:
                pred_at_obs = adr_1d_analytic(
                    distance, np.maximum(obs_bt_t, 1e-3),
                    v_mid, D_mid, R, lam, c0
                )
                lo_at_obs = adr_1d_analytic(
                    distance, np.maximum(obs_bt_t, 1e-3),
                    v_lo, D_lo, R, lam, c0
                )
                hi_at_obs = adr_1d_analytic(
                    distance, np.maximum(obs_bt_t, 1e-3),
                    v_hi, D_hi, R, lam, c0
                )

            rmse = float(np.sqrt(np.mean((pred_at_obs - obs_bt_c) ** 2)))
            denom = float(np.sum((obs_bt_c - np.mean(obs_bt_c)) ** 2))
            if denom > 0:
                nse = 1.0 - float(np.sum((pred_at_obs - obs_bt_c) ** 2)) / denom
            else:
                nse = None
            inside = (obs_bt_c >= lo_at_obs) & (obs_bt_c <= hi_at_obs)
            coverage = float(np.mean(inside))
            bt_metrics = {
                "n": int(len(obs_bt_c)),
                "rmse": rmse,
                "nse": nse,
                "coverage": coverage,
            }

    # ── Key metrics ──────────────────────────────────────────
    st.markdown("##### Key Transport Metrics")
    m1, m2, m3 = st.columns(3)
    tt = travel_time(distance, v_mid, R)
    pl = plume_length(t_max, v_mid, R, lam)
    m1.metric("Pore-water velocity v", f"{v_mid:.3f} cm/h")
    m2.metric("Retardation R", f"{R:.2f}")
    m3.metric("Travel time to x", f"{tt:.1f} h ({tt/24:.2f} d)")

    m4, m5, m6 = st.columns(3)
    m4.metric("Plume length at t_max", f"{pl:.1f} cm")
    m5.metric("Decay λ", f"{lam:.3e} 1/h" if lam > 0 else "0 (conservative)")
    m6.metric("Dispersion D", f"{D_mid:.2f} cm²/h")

    # Phase + mechanism caption
    st.caption(
        f"**Phase:** `{phase}` · **R mechanism:** {R_mechanism}"
        + (
            f" · **Particle radius:** {particle_radius_um:.3g} µm"
            if particle_radius_um is not None
            else ""
        )
    )
    if napl:
        st.caption(
            "⚠️ NAPL phase — the ADR model treats this as a dissolved solute. "
            "Use the output as a screening-level estimate only."
        )

    if bt_metrics is not None:
        st.markdown("##### Fit to Observed Breakthrough Data")
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("N observations", f"{bt_metrics['n']}")
        f2.metric("RMSE", f"{bt_metrics['rmse']:.3f}")
        f3.metric("NSE", "—" if bt_metrics["nse"] is None
                  else f"{bt_metrics['nse']:.3f}")
        f4.metric(f"{int(confidence*100)}% PI coverage",
                  f"{bt_metrics['coverage']*100:.1f}%")

    # ── Breakthrough plot ────────────────────────────────────
    st.markdown("##### Breakthrough Curve")
    st.plotly_chart(
        _make_breakthrough_fig(
            t, C_mid, C_lo, C_hi, distance, contam, confidence,
            obs_t=obs_bt_t, obs_c=obs_bt_c,
        ),
        use_container_width=True,
    )

    # ── Concentration profile at a chosen time ───────────────
    st.markdown("##### Concentration Profile C(x)")
    t_eval = st.slider(
        "Time for profile (h)",
        min_value=1.0,
        max_value=float(t_max),
        value=float(min(t_max, 24.0 * 7)),
        step=1.0,
        key="tr_t_eval",
    )
    x_grid = np.linspace(0.0, max(distance * 3.0, 100.0), 200)
    t_arr = np.full_like(x_grid, max(t_eval, 1e-3))
    if particulate:
        Cx_mid, _ = particle_transport_1d(
            x_grid, t_arr, v_mid, D_mid,
            attachment_k=attach_k, lam=lam, c0=c0,
        )
        Cx_lo, _ = particle_transport_1d(
            x_grid, t_arr, v_lo, D_lo,
            attachment_k=attach_k, lam=lam, c0=c0,
        )
        Cx_hi, _ = particle_transport_1d(
            x_grid, t_arr, v_hi, D_hi,
            attachment_k=attach_k, lam=lam, c0=c0,
        )
    else:
        Cx_mid = adr_1d_analytic(x_grid, t_arr, v_mid, D_mid, R, lam, c0)
        Cx_lo = adr_1d_analytic(x_grid, t_arr, v_lo, D_lo, R, lam, c0)
        Cx_hi = adr_1d_analytic(x_grid, t_arr, v_hi, D_hi, R, lam, c0)

    if bt_df is not None and not bt_df.empty:
        tol_t = max(1.0, 0.05 * t_eval)
        prof_slice = bt_df[np.abs(bt_df["time"] - t_eval) <= tol_t]
        if not prof_slice.empty:
            obs_profile_x = prof_slice["distance"].to_numpy()
            obs_profile_c = prof_slice["concentration"].to_numpy()

    st.plotly_chart(
        _make_profile_fig(
            x_grid, Cx_mid, Cx_lo, Cx_hi, t_eval, contam, confidence,
            obs_x=obs_profile_x, obs_c=obs_profile_c,
        ),
        use_container_width=True,
    )

    # ── 3D plume surface ─────────────────────────────────────
    st.markdown("##### 3D Plume Surface C(x, t)")
    st.caption("Drag to rotate · hover for values")
    x_3d = np.linspace(0.0, max(distance * 3.0, 100.0), 80)
    t_3d = np.linspace(1e-2, t_max, 80)
    X3, T3 = np.meshgrid(x_3d, t_3d)
    if particulate:
        C3, _ = particle_transport_1d(
            X3.ravel(), T3.ravel(), v_mid, D_mid,
            attachment_k=attach_k, lam=lam, c0=c0,
        )
    else:
        C3 = adr_1d_analytic(
            X3.ravel(), T3.ravel(), v_mid, D_mid, R, lam, c0
        )
    C3 = C3.reshape(X3.shape)
    st.plotly_chart(
        _make_plume_3d_fig(x_3d, t_3d, C3, contam),
        use_container_width=True,
    )

    # ── Notes ────────────────────────────────────────────────
    with st.expander("ℹ️ Model assumptions"):
        st.markdown(
            f"""
            - **Phase:** `{phase}` — {phase_advisory(phase)}
            - **Retardation mechanism:** {R_mechanism}.
            - 1D advection–dispersion with first-order decay
              (`λ = ln2 / t½`); conservative species have `λ = 0`.
            - Dispersion `D = α·v + D_mol` with α = 0.1 cm,
              D_mol = 1 cm²/h.
            - Pore-water velocity `v = Ksat · i / θ`, driven by the
              predicted Ksat; the PI band on Ksat propagates directly
              to the PI band on C(t) and C(x).
            - Ogata–Banks analytic solution with decay; no
              two-site/kinetic sorption, no preferential flow.
            - Particulate phases use attachment-based retardation
              (`R = 1 / (1 - f_attached)`) instead of linear Kd.
            - Custom contaminant properties and observed breakthrough
              data are uploaded via the two expanders at the top.
            """
        )

    # ── Return state for CSV export / downstream use ─────────
    return {
        "v": v_mid,
        "v_lo": v_lo,
        "v_hi": v_hi,
        "R": R,
        "lam": lam,
        "D": D_mid,
        "t": t,
        "C_mid": C_mid,
        "C_lo": C_lo,
        "C_hi": C_hi,
        "x_grid": x_grid,
        "Cx_mid": Cx_mid,
        "Cx_lo": Cx_lo,
        "Cx_hi": Cx_hi,
        "t_eval": t_eval,
        "travel_time_h": tt,
        "plume_length_cm": pl,
        "contaminant": contam,
        "phase": phase,
        "kd": kd,
        "porosity": porosity,
        "gradient": gradient,
        "distance": distance,
        "t_max": t_max,
        "c0": c0,
        "confidence": confidence,
        "bt_metrics": bt_metrics,
        "custom_contaminants": custom_contams,
        "observed_bt_df": bt_df,
    }