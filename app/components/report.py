import json
import os
import tempfile
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fpdf import FPDF

from soil_hydraulics import van_genuchten_k, van_genuchten_theta
from soil_hydraulics.transport import (
    adr_1d_analytic,
    retardation_factor,
    attachment_factor,
    is_particulate_phase,
    is_napl_phase,
    phase_advisory,
)
from soil_hydraulics.ai_agents import build_report_context, generate_narrative
from soil_hydraulics.manifest import load_manifest, manifest_summary

FEATURE_ORDER = ["sand", "silt", "clay", "bd", "om", "ph", "ec", "wc"]
DEFAULT_VG = (0.02, 0.45, 0.02, 1.5)

TREATMENT_MARKERS = [
    "o", "s", "D", "^", "v", "P", "X", "*", "p", "h",
]


class ReportPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.cell(0, 8, "Soil Hydraulic Property Prediction Report", ln=True, align="C")
        self.ln(2)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


# ─────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────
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


def _ascii(text: str) -> str:
    s = str(text)
    replacements = {
        "θ": "theta", "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta",
        "µ": "u", "μ": "u", "°": " deg",
        "–": "-", "—": "-", "‑": "-", "‒": "-", "―": "-", "−": "-",
        "“": '"', "”": '"', "‘": "'", "’": "'",
        "≤": "<=", "≥": ">=", "±": "+/-", "×": "x", "÷": "/",
        "…": "...", "•": "-", "·": ".", "\u00a0": " ", "\u202f": " ", "\u2009": " ",
        "\u200b": "", "\ufeff": "",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    s = s.replace("?=", "=").replace("=?", "=")
    s = s.replace("?%", "%").replace("?cm", " cm").replace("?g/cm", " g/cm")
    s = s.replace("\\(", "").replace("\\)", "")
    s = s.replace("\\mathrm{", "").replace("\\~", " ")
    s = s.replace("\\%", "%").replace("\\,", " ")
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\\", "")
    return s.encode("latin-1", errors="replace").decode("latin-1")


def _make_curve_png_multi(curves, confidence):
    n = len(curves)
    if n == 0:
        return None
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6 * ncols, 2.9 * nrows),
        dpi=150, facecolor="white", squeeze=False
    )
    h = np.logspace(-1, 3, 120)

    all_k = []
    curve_data = []
    for name, pred, lo, hi, vg_params in curves:
        theta_r, theta_s, alpha, n_vg = vg_params
        k_mid = van_genuchten_k(h, pred, theta_r, theta_s, alpha, n_vg)
        k_lo = van_genuchten_k(h, max(lo, 1e-6), theta_r, theta_s, alpha, n_vg)
        k_hi = van_genuchten_k(h, max(hi, 1e-6), theta_r, theta_s, alpha, n_vg)
        curve_data.append((name, k_mid, k_lo, k_hi))
        all_k.extend(list(k_lo))
        all_k.extend(list(k_hi))
        all_k.extend(list(k_mid))
    y_min_log = _y_lower_log(all_k, pad=0.1)
    y_max_log = _y_upper_log(all_k, pad=0.1)

    for idx, (name, k_mid, k_lo, k_hi) in enumerate(curve_data):
        ax = axes[idx // ncols][idx % ncols]
        ax.fill_between(h, k_lo, k_hi, color="gray", alpha=0.25,
                        label=f"{int(confidence*100)}% PI")
        ax.plot(h, k_mid, color="black", lw=2, label="Predicted K(h)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(_ascii(name), fontsize=9)
        ax.set_xlabel("Suction |h| (cm)")
        ax.set_ylabel("K (cm/h)")
        ax.set_ylim(bottom=y_min_log, top=y_max_log)
        ax.grid(False, which="both")
        ax.minorticks_off()
        ax.legend(fontsize=7)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.tight_layout()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    fig.savefig(tmp.name, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return tmp.name


def _make_surface_png_multi(samples_results, X_train=None, y_train=None, overlay_points=False):
    n = len(samples_results)
    if n == 0:
        return None
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))

    fig = plt.figure(figsize=(6.5 * ncols, 3.8 * nrows), dpi=150, facecolor="white")

    sand_grid = np.linspace(10, 80, 30)
    clay_grid = np.linspace(5, 50, 30)
    SAND, CLAY = np.meshgrid(sand_grid, clay_grid)
    SILT = 100 - SAND - CLAY
    valid = SILT >= 0

    all_z = []
    sample_data = []
    for item in samples_results:
        model = item["model"]
        inputs = item["inputs"] if item.get("inputs") is not None else item.get("features")
        name = item["name"]
        active_keys = [k for k in FEATURE_ORDER if inputs.get(k) is not None]
        grid_cols = []
        for k in active_keys:
            if k == "sand":
                grid_cols.append(SAND[valid])
            elif k == "silt":
                grid_cols.append(SILT[valid])
            elif k == "clay":
                grid_cols.append(CLAY[valid])
            else:
                grid_cols.append(np.full(valid.sum(), inputs[k]))
        Xs = np.column_stack(grid_cols)
        Z = np.full(SAND.shape, np.nan)
        Z[valid] = model.predict(Xs)
        Z_log = np.log10(np.maximum(Z, 1e-8))
        sample_data.append((name, Z_log))
        all_z.extend(list(Z_log[valid]))

    z_min = float(min(all_z)) - 0.1 if all_z else 0.0
    z_max = float(max(all_z)) + 0.1 if all_z else 1.0
    norm = plt.Normalize(vmin=z_min, vmax=z_max)

    for idx, (name, Z_log) in enumerate(sample_data):
        ax = fig.add_subplot(nrows, ncols, idx + 1, projection="3d")
        ax.set_facecolor("white")
        surf = ax.plot_surface(
            CLAY, SAND, Z_log, cmap="viridis", norm=norm,
            edgecolor="none", alpha=0.95, antialiased=True
        )
        if overlay_points and X_train is not None and y_train is not None:
            s_idx = FEATURE_ORDER.index("sand")
            c_idx = FEATURE_ORDER.index("clay")
            ok = (
                np.isfinite(X_train[:, s_idx])
                & np.isfinite(X_train[:, c_idx])
                & np.isfinite(y_train)
                & (y_train > 0)
            )
            ax.scatter(
                X_train[ok, c_idx],
                X_train[ok, s_idx],
                np.log10(y_train[ok]),
                color="red", s=6, alpha=0.65, depthshade=True, label="Training"
            )
        ax.set_xlabel("Clay (%)", labelpad=5)
        ax.set_ylabel("Sand (%)", labelpad=5)
        ax.set_zlabel("log10 Ksat", labelpad=6)
        ax.set_zlim(z_min, z_max)
        ax.set_title(_ascii(name), fontsize=9)
        ax.zaxis._axinfo["juggled"] = (1, 2, 0)
        ax.zaxis.set_rotate_label(True)
        ax.zaxis.label.set_rotation(90)
        ax.view_init(elev=25, azim=-45)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor("lightgray")
        ax.yaxis.pane.set_edgecolor("lightgray")
        ax.zaxis.pane.set_edgecolor("lightgray")
        fig.colorbar(
            surf, ax=ax, shrink=0.5, pad=0.08, label="log10 Ksat",
            ticks=[z_min, (z_min + z_max) / 2, z_max],
        )

    fig.tight_layout()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    fig.savefig(tmp.name, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return tmp.name


def _make_time_series_multi_png(wrc_data):
    time = wrc_data["time"]
    h_obs = wrc_data["h_obs"]
    treatments = wrc_data["treatments"]

    fig, ax1 = plt.subplots(figsize=(6.5, 3.4), dpi=150, facecolor="white")
    ax1.set_facecolor("white")
    all_theta = []
    for idx, (name, tr) in enumerate(treatments.items()):
        display = tr.get("display_name", name)
        marker = TREATMENT_MARKERS[idx % len(TREATMENT_MARKERS)]
        ax1.plot(
            time,
            tr["theta"],
            color=tr["color"],
            lw=1.8,
            marker=marker,
            markersize=4.5,
            markevery=max(1, len(time) // 12),
            label=_ascii(display),
        )
        all_theta.extend(list(tr["theta"][np.isfinite(tr["theta"])]))

    ax1.set_ylim(top=_y_upper_linear(all_theta, pad=0.1))
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Volumetric water content")
    ax1.grid(False)
    ax1.legend(
        fontsize=7,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=min(len(treatments), 3),
        frameon=False,
    )

    ax2 = ax1.twinx()
    ax2.plot(time, h_obs, color="#555555", lw=1.2, ls="--", label="|h|(t)")
    h_fin = [v for v in h_obs if np.isfinite(v)]
    ax2.set_ylim(top=_y_upper_linear(h_fin, pad=0.1))
    ax2.set_ylabel("Suction |h| (cm)", color="#555555")
    ax2.tick_params(axis="y", labelcolor="#555555")
    ax2.grid(False)

    fig.tight_layout()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    fig.savefig(tmp.name, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return tmp.name


def _make_wrc_grid_png(wrc_data):
    h_obs = wrc_data["h_obs"]
    treatments = wrc_data["treatments"]
    n = len(treatments)
    if n == 0:
        return None
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))

    h_min = max(
        1e-2,
        float(np.nanmin(h_obs[np.isfinite(h_obs) & (h_obs > 0)]))
        if np.any(np.isfinite(h_obs) & (h_obs > 0)) else 0.1
    )
    h_max = max(1e1, float(np.nanmax(h_obs[np.isfinite(h_obs)])) * 1.2)
    h_grid = np.logspace(np.log10(h_min), np.log10(h_max), 200)

    all_theta = []
    precomputed = []
    for idx, (name, tr) in enumerate(treatments.items()):
        display = tr.get("display_name", name)
        tv = tr["theta"]
        mask = np.isfinite(h_obs) & np.isfinite(tv)
        theta_fit = van_genuchten_theta(
            h_grid, tr["theta_r"], tr["theta_s"], tr["alpha"], tr["n"]
        )
        marker = TREATMENT_MARKERS[idx % len(TREATMENT_MARKERS)]
        precomputed.append((display, tr, tv, mask, theta_fit, marker))
        all_theta.extend(list(tv[mask]))
        all_theta.extend(list(theta_fit))
    y_max_theta = _y_upper_linear(all_theta, pad=0.1)

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6 * ncols, 2.9 * nrows),
        dpi=150, facecolor="white", squeeze=False
    )

    for idx, (display, tr, tv, mask, theta_fit, marker) in enumerate(precomputed):
        ax = axes[idx // ncols][idx % ncols]
        ax.set_facecolor("white")
        ax.scatter(
            np.abs(h_obs[mask]), tv[mask],
            color=tr["color"], s=18, alpha=0.75, label="Observed", marker=marker
        )
        ax.plot(h_grid, theta_fit, color=tr["color"], lw=2, label="Fitted")
        ax.set_xscale("log")
        ax.set_ylim(0, y_max_theta)
        ax.set_title(_ascii(display), fontsize=9)
        ax.set_xlabel("Suction |h| (cm)")
        ax.set_ylabel("Volumetric water content")
        ax.grid(False, which="both")
        ax.minorticks_off()
        ax.legend(fontsize=7)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.tight_layout()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    fig.savefig(tmp.name, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return tmp.name


def _print_table(pdf, headers, rows, col_widths=None, header_fill=None):
    n = len(headers)
    if col_widths is None:
        col_widths = [190 / n] * n

    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 9)
    if header_fill is not None:
        pdf.set_fill_color(*header_fill)
    for w, h_text in zip(col_widths, headers):
        pdf.cell(w, 7, _ascii(h_text), border=1, align="C",
                 fill=header_fill is not None)
    pdf.ln()

    pdf.set_font("Helvetica", "", 9)
    for row in rows:
        pdf.set_x(pdf.l_margin)
        for w, val in zip(col_widths, row):
            pdf.cell(w, 6, _ascii(val), border=1, align="C")
        pdf.ln()


def _print_narrative(pdf, text: str):
    pdf.set_font("Helvetica", "", 9)
    pdf.set_left_margin(10)
    pdf.set_right_margin(12)

    for line in _ascii(text).splitlines():
        line = line.rstrip()
        if not line:
            pdf.ln(3)
            continue

        stripped = line.lstrip()
        is_heading = (
            bool(stripped[:2].isdigit() and (stripped[2:3] in (".", ")")))
            or stripped.lower().startswith(
                ("executive summary", "materials", "methodology", "results",
                 "analysis", "limitations", "conclusion")
            )
        )

        pdf.set_x(pdf.l_margin)
        if is_heading:
            pdf.set_font("Helvetica", "B", 10)
            pdf.multi_cell(pdf.epw, 5.5, line)
            pdf.set_font("Helvetica", "", 9)
        else:
            pdf.multi_cell(pdf.epw, 5, line)
    pdf.ln(2)


# ── reproducibility manifest page ──
def _render_reproducibility_page(pdf):
    """Add a Reproducibility page to the PDF if manifest.json exists."""
    try:
        models_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "models",
        )
        manifest = load_manifest(models_dir)
    except Exception:
        manifest = None

    if manifest is None:
        return

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_x(pdf.l_margin)
    pdf.cell(0, 8, "Reproducibility Manifest", ln=True)
    pdf.ln(1)

    pdf.set_font("Helvetica", "I", 8)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        pdf.epw, 4.5,
        _ascii(
            "This record identifies the exact model, dataset, and software "
            "environment used to produce this report. Cite it alongside the "
            "report so results can be reproduced."
        ),
    )
    pdf.ln(3)

    summary = manifest_summary(manifest)
    _print_table(
        pdf,
        ["Field", "Value"],
        [[k, str(v)] for k, v in summary.items()],
        col_widths=[60, 130],
        header_fill=(46, 134, 171),
    )
    pdf.ln(3)

    # Full JSON in a small monospace block
    pdf.set_font("Courier", "", 7)
    pdf.set_x(pdf.l_margin)
    try:
        pretty = json.dumps(manifest, indent=2)
    except Exception:
        pretty = str(manifest)
    if len(pretty) > 4000:
        pretty = pretty[:4000] + "\n... (truncated; see models/manifest.json)"
    pdf.multi_cell(pdf.epw, 3.5, _ascii(pretty))


# ── transport ──
def _make_transport_png(
    contaminant, phase, R, lam, D, v_mid, v_lo, v_hi,
    distance, t_max, c0, confidence,
    attachment_k=None,
):
    """
    Two-panel PNG: breakthrough curve + concentration profile.
    Works for dissolved and particulate phases.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), dpi=150, facecolor="white")

    t = np.linspace(1e-3, t_max, 300)
    if phase in ("solid", "microplastic", "nanoparticle"):
        from soil_hydraulics.transport import particle_transport_1d
        attach = attachment_k if attachment_k is not None else 0.0
        C_mid, _ = particle_transport_1d(
            distance, t, v_mid, D, attachment_k=attach, lam=lam, c0=c0
        )
        C_lo, _ = particle_transport_1d(
            distance, t, v_lo, D, attachment_k=attach, lam=lam, c0=c0
        )
        C_hi, _ = particle_transport_1d(
            distance, t, v_hi, D, attachment_k=attach, lam=lam, c0=c0
        )
    else:
        C_mid = adr_1d_analytic(distance, t, v_mid, D, R, lam, c0)
        C_lo = adr_1d_analytic(distance, t, v_lo, D, R, lam, c0)
        C_hi = adr_1d_analytic(distance, t, v_hi, D, R, lam, c0)

    ax = axes[0]
    ax.fill_between(t, C_lo, C_hi, color="gray", alpha=0.25,
                    label=f"{int(confidence*100)}% PI")
    ax.plot(t, C_mid, color="black", lw=2, label="C(t)")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(f"Concentration at x = {distance:.0f} cm")
    ax.set_title(f"Breakthrough — {_ascii(contaminant)}", fontsize=9)
    ax.grid(False)
    ax.legend(fontsize=7)

    x = np.linspace(0.0, max(distance * 3.0, 100.0), 200)
    t_eval = max(t_max * 0.5, 1.0)
    t_arr = np.full_like(x, t_eval)
    if phase in ("solid", "microplastic", "nanoparticle"):
        attach = attachment_k if attachment_k is not None else 0.0
        from soil_hydraulics.transport import particle_transport_1d
        Cx_mid, _ = particle_transport_1d(
            x, t_arr, v_mid, D, attachment_k=attach, lam=lam, c0=c0
        )
        Cx_lo, _ = particle_transport_1d(
            x, t_arr, v_lo, D, attachment_k=attach, lam=lam, c0=c0
        )
        Cx_hi, _ = particle_transport_1d(
            x, t_arr, v_hi, D, attachment_k=attach, lam=lam, c0=c0
        )
    else:
        Cx_mid = adr_1d_analytic(x, t_arr, v_mid, D, R, lam, c0)
        Cx_lo = adr_1d_analytic(x, t_arr, v_lo, D, R, lam, c0)
        Cx_hi = adr_1d_analytic(x, t_arr, v_hi, D, R, lam, c0)

    ax = axes[1]
    ax.fill_between(x, Cx_lo, Cx_hi, color="gray", alpha=0.25,
                    label=f"{int(confidence*100)}% PI")
    ax.plot(x, Cx_mid, color="black", lw=2, label="C(x)")
    ax.set_xlabel("Distance x (cm)")
    ax.set_ylabel("Concentration")
    ax.set_title(
        f"Profile at t = {t_eval:.0f} h — {_ascii(contaminant)}", fontsize=9
    )
    ax.grid(False)
    ax.legend(fontsize=7)

    fig.tight_layout()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    fig.savefig(tmp.name, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return tmp.name


def _render_transport_section_in_pdf(
    pdf, transport_state, confidence
):
    if transport_state is None:
        return

    contaminant = transport_state.get("contaminant", "")
    phase = transport_state.get("phase", "dissolved")
    R = transport_state.get("R", 1.0)
    lam = transport_state.get("lam", 0.0)
    D = transport_state.get("D", 1.0)
    v = transport_state.get("v", 0.0)
    v_lo = transport_state.get("v_lo", v)
    v_hi = transport_state.get("v_hi", v)
    distance = transport_state.get("distance", 500.0)
    t_max = transport_state.get("t_max", 720.0)
    c0 = transport_state.get("c0", 10.0)
    tt = transport_state.get("travel_time_h", 0.0)
    pl = transport_state.get("plume_length_cm", 0.0)
    bt_metrics = transport_state.get("bt_metrics")
    attachment_k = None

    custom = transport_state.get("custom_contaminants") or {}
    if contaminant in custom:
        attachment_k = custom[contaminant].get("attachment_k")

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_x(pdf.l_margin)
    pdf.cell(0, 8, "Contaminant Fate & Transport", ln=True)
    pdf.ln(1)

    pdf.set_font("Helvetica", "", 9)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        pdf.epw, 5,
        _ascii(
            f"Contaminant: {contaminant} | Phase: {phase} | "
            f"Kd: {transport_state.get('kd', 0):.2f} cm3/g | "
            f"R: {R:.2f} | lambda: {lam:.3e} 1/h"
        ),
    )
    pdf.ln(1)

    advisory = phase_advisory(phase)
    if advisory:
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 4.5, _ascii(advisory))
        pdf.ln(2)

    pdf.set_font("Helvetica", "B", 10)
    pdf.set_x(pdf.l_margin)
    pdf.cell(0, 6, "Key transport metrics", ln=True)
    pdf.ln(1)
    _print_table(
        pdf,
        ["v (cm/h)", "Travel time (h)", "Plume length (cm)", "D (cm2/h)"],
        [[
            f"{v:.3f}",
            f"{tt:.1f} ({tt/24:.2f} d)",
            f"{pl:.1f}",
            f"{D:.2f}",
        ]],
        col_widths=[45, 55, 50, 40],
    )
    pdf.ln(3)

    if bt_metrics is not None:
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 6, "Fit to observed breakthrough data", ln=True)
        pdf.ln(1)
        nse_val = bt_metrics.get("nse")
        nse_str = "-" if nse_val is None else f"{nse_val:.3f}"
        _print_table(
            pdf,
            ["N obs", "RMSE", "NSE", "PI coverage"],
            [[
                f"{bt_metrics.get('n', 0)}",
                f"{bt_metrics.get('rmse', 0):.3f}",
                nse_str,
                f"{bt_metrics.get('coverage', 0)*100:.1f}%",
            ]],
            col_widths=[35, 50, 50, 55],
        )
        pdf.ln(3)

    png = _make_transport_png(
        contaminant, phase, R, lam, D, v, v_lo, v_hi,
        distance, t_max, c0, confidence,
        attachment_k=attachment_k,
    )
    if png:
        try:
            pdf.image(png, x=10, w=190)
        finally:
            os.unlink(png)


def build_report_pdf(
    brand, inputs, confidence, pred, lo, hi, residual_std, model,
    wrc_data=None, batch_samples=None, batch_preds=None,
    report_mode="full", use_wrc_params=False, overlay_train=False,
    X_train=None, y_train=None, ai_settings=None, ai_narrative=None,
    ai_error=None,
    transport_state=None,
):
    pdf = ReportPDF()
    pdf.add_page()
    pdf.set_left_margin(10)
    pdf.set_right_margin(12)
    pdf.set_font("Helvetica", "", 10)

    pdf.set_x(pdf.l_margin)
    pdf.cell(0, 6, _ascii(f"App: {brand['app_name']}"), ln=True)
    pdf.set_x(pdf.l_margin)
    pdf.cell(0, 6, _ascii(f"Report Mode: {report_mode}"), ln=True)
    pdf.set_x(pdf.l_margin)
    pdf.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    if ai_settings and ai_settings.get("provider", "none") != "none":
        pdf.set_x(pdf.l_margin)
        pdf.cell(
            0, 6,
            _ascii(f"AI Interpretation Provider: {ai_settings.get('provider')} / "
                   f"{ai_settings.get('model', '')}"),
            ln=True,
        )
    pdf.ln(4)

    if ai_error:
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5, _ascii(f"AI note: {ai_error}"))
        pdf.ln(2)

    if ai_narrative and ai_settings and ai_settings.get("include_in_pdf", True):
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 8, "Scientific Interpretation", ln=True)
        pdf.ln(1)
        _print_narrative(pdf, ai_narrative)
        pdf.add_page()

    include_single = report_mode in ("single", "full")
    include_batch = bool(report_mode in ("batch", "full") and batch_samples)
    include_wrc = bool(report_mode in ("wrc", "full") and wrc_data is not None)

    def _resolve_vg(treatment_obj):
        if use_wrc_params and treatment_obj is not None:
            return (
                treatment_obj["theta_r"],
                treatment_obj["theta_s"],
                treatment_obj["alpha"],
                treatment_obj["n"],
            )
        return DEFAULT_VG

    if include_single:
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 7, "Single Sample - Input Soil Properties", ln=True)
        pdf.ln(1)
        labels = {
            "sand": "Sand (%)", "silt": "Silt (%)", "clay": "Clay (%)",
            "bd": "BD (g/cm3)", "om": "OM (%)", "ph": "pH",
            "ec": "EC (dS/m)", "wc": "WC (%)",
        }
        active = [(k, v) for k, v in inputs.items() if v is not None]
        _print_table(
            pdf,
            [labels.get(k, k) for k, _ in active],
            [[f"{v:.3f}" if isinstance(v, float) else str(v) for _, v in active]],
        )
        pdf.ln(3)

        pdf.set_font("Helvetica", "B", 11)
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 7, "Single Sample - Prediction", ln=True)
        pdf.ln(1)
        _print_table(
            pdf,
            ["Ksat (cm/h)", f"{int(confidence*100)}% PI Lower",
             f"{int(confidence*100)}% PI Upper", "Residual Std"],
            [[f"{pred:.3f}", f"{lo:.3f}", f"{hi:.3f}", f"{residual_std:.4f}"]],
        )
        pdf.ln(2)

        if getattr(model, "use_log_target", False):
            pdf.set_font("Helvetica", "I", 8)
            pdf.set_x(pdf.l_margin)
            pdf.cell(0, 5, "Note: Ksat trained on log10 scale; results back-transformed to cm/h.", ln=True)
            pdf.ln(2)

        vg_single = DEFAULT_VG
        if use_wrc_params and wrc_data is not None and wrc_data.get("treatments"):
            first_tr = next(iter(wrc_data["treatments"].values()))
            vg_single = _resolve_vg(first_tr)

        png_k = _make_curve_png_multi([("Selected Sample", pred, lo, hi, vg_single)], confidence)
        if png_k:
            try:
                pdf.image(png_k, x=10, w=180)
            finally:
                os.unlink(png_k)

        png_3d = _make_surface_png_multi(
            [{"name": "Selected Sample", "model": model, "inputs": inputs}],
            X_train=X_train, y_train=y_train, overlay_points=overlay_train
        )
        if png_3d:
            try:
                pdf.image(png_3d, x=10, w=180)
            finally:
                os.unlink(png_3d)

    if include_batch:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 7, f"Batch Samples ({len(batch_samples)})", ln=True)
        pdf.ln(1)

        b_headers = ["Sample", "Matched WRC", "Sand", "Silt", "Clay",
                     "Ksat (cm/h)", "PI Lower", "PI Upper"]
        b_rows = []
        for s in batch_samples:
            f = s["features"]
            p = s["pred"]
            l = s["lo"]
            h_ = s["hi"]
            b_rows.append([
                s["name"],
                s.get("treatment_display") or "-",
                f"{f.get('sand', 0):.1f}" if f.get("sand") is not None else "-",
                f"{f.get('silt', 0):.1f}" if f.get("silt") is not None else "-",
                f"{f.get('clay', 0):.1f}" if f.get("clay") is not None else "-",
                f"{p:.3f}", f"{l:.3f}", f"{h_:.3f}",
            ])
        _print_table(pdf, b_headers, b_rows,
                     col_widths=[24, 24, 18, 18, 18, 26, 26, 26])
        pdf.ln(4)

        curves = []
        surfaces = []
        for s in batch_samples:
            vg = _resolve_vg(s.get("treatment"))
            label = s.get("treatment_display") or s["name"]
            curves.append((label, s["pred"], s["lo"], s["hi"], vg))
            surfaces.append({
                "name": label,
                "model": s["model"],
                "inputs": s["features"],
            })

        png_k = _make_curve_png_multi(curves, confidence)
        if png_k:
            try:
                pdf.image(png_k, x=10, w=180)
            finally:
                os.unlink(png_k)

        pdf.add_page()
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 7, "Batch - 3D Ksat Surfaces (2-column grid)", ln=True)
        pdf.ln(2)

        png_3d = _make_surface_png_multi(
            surfaces, X_train=X_train, y_train=y_train, overlay_points=overlay_train
        )
        if png_3d:
            try:
                pdf.image(png_3d, x=10, w=180)
            finally:
                os.unlink(png_3d)

    if include_wrc:
        treatments = wrc_data["treatments"]
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 7, f"Time-Series WRC ({len(treatments)} treatments)", ln=True)
        pdf.ln(1)

        wrc_headers = ["Treatment", "theta_r", "theta_s", "alpha (1/cm)", "n"]
        wrc_rows = [
            [tr.get("display_name", name), f"{tr['theta_r']:.4f}", f"{tr['theta_s']:.4f}",
             f"{tr['alpha']:.4f}", f"{tr['n']:.3f}"]
            for name, tr in treatments.items()
        ]
        _print_table(pdf, wrc_headers, wrc_rows,
                     col_widths=[38, 30, 30, 40, 30])
        pdf.ln(4)

        png_ts = _make_time_series_multi_png(wrc_data)
        if png_ts:
            try:
                pdf.image(png_ts, x=10, w=180)
            finally:
                os.unlink(png_ts)

        pdf.ln(2)
        png_wrc = _make_wrc_grid_png(wrc_data)
        if png_wrc:
            try:
                pdf.image(png_wrc, x=10, w=180)
            finally:
                os.unlink(png_wrc)

        pdf.add_page()
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 7, "Time-Series WRC - K(h) Curves per Treatment", ln=True)
        pdf.ln(1)

        matched_by_key = {}
        if batch_samples:
            matched_by_key = {
                s.get("treatment_key"): s
                for s in batch_samples
                if s.get("treatment_key")
            }

        wrc_curves = []
        for name, tr in treatments.items():
            display = tr.get("display_name", name)
            vg = _resolve_vg(tr) if use_wrc_params else DEFAULT_VG
            matched = matched_by_key.get(name)
            ksat_p = matched["pred"] if matched else pred
            ksat_lo = matched["lo"] if matched else lo
            ksat_hi = matched["hi"] if matched else hi
            wrc_curves.append((display, ksat_p, ksat_lo, ksat_hi, vg))

        png_k_wrc = _make_curve_png_multi(wrc_curves, confidence)
        if png_k_wrc:
            try:
                pdf.image(png_k_wrc, x=10, w=180)
            finally:
                os.unlink(png_k_wrc)

        pdf.ln(2)
        matched_for_wrc = []
        if batch_samples:
            for name, tr in treatments.items():
                if name in matched_by_key:
                    s = matched_by_key[name]
                    matched_for_wrc.append({
                        "name": tr.get("display_name", name),
                        "model": s["model"],
                        "inputs": s["features"],
                    })
        if not matched_for_wrc:
            matched_for_wrc = [
                {"name": "Sidebar Sample", "model": model, "inputs": inputs}
            ]

        title_3d_wrc = (
            "Time-Series WRC - 3D Ksat Surfaces per Treatment"
            if len(matched_for_wrc) > 1 and batch_samples
            else "3D Ksat Surface (Sidebar Sample)"
        )
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 7, title_3d_wrc, ln=True)
        pdf.ln(1)

        png_3d_wrc = _make_surface_png_multi(
            matched_for_wrc, X_train=X_train, y_train=y_train, overlay_points=overlay_train
        )
        if png_3d_wrc:
            try:
                pdf.image(png_3d_wrc, x=10, w=180)
            finally:
                os.unlink(png_3d_wrc)

    if transport_state is not None:
        _render_transport_section_in_pdf(pdf, transport_state, confidence)

    # ── Reproducibility manifest page ──
    _render_reproducibility_page(pdf)

    pdf.ln(2)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_x(pdf.l_margin)
    pdf.cell(0, 5, _ascii(brand.get("footer_text", "")), ln=True)

    return bytes(pdf.output())


def render_export_section(
    brand, inputs, confidence, pred, lo, hi, residual_std, model,
    wrc_data=None, batch_results=None, batch_preds=None,
    use_wrc_params=False, overlay_train=False,
    X_train=None, y_train=None, ai_settings=None,
    transport_state=None,
):
    import streamlit as st

    st.subheader("Export PDF Report")

    has_single = True
    has_batch = bool(batch_results)
    has_wrc = wrc_data is not None
    has_transport = transport_state is not None

    options = []
    if has_single:
        options.append("Single Sample Report")
    if has_batch:
        options.append("Batch Samples Report")
    if has_wrc:
        options.append("Time-Series WRC Report")
    if sum([has_single, has_batch, has_wrc, has_transport]) > 1:
        options.append("Full Combined Report")

    current = st.session_state.get("report_mode_choice")
    if current not in options:
        if "Full Combined Report" in options:
            st.session_state.report_mode_choice = "Full Combined Report"
        else:
            st.session_state.report_mode_choice = options[0]

    choice = st.radio(
        "What to include in the PDF report:",
        options=options,
        index=options.index(st.session_state.report_mode_choice),
        horizontal=True,
        key="report_mode_choice",
    )

    mode_map = {
        "Single Sample Report": "single",
        "Batch Samples Report": "batch",
        "Time-Series WRC Report": "wrc",
        "Full Combined Report": "full",
    }
    report_mode = mode_map[choice]

    ai_on = bool(ai_settings and ai_settings.get("provider", "none") != "none")
    if ai_on:
        st.caption(
            f"AI interpretation enabled via **{ai_settings['provider']}** "
            f"(`{ai_settings.get('model', '')}`)."
        )

    if has_transport:
        st.caption(
            "✓ Contaminant transport section will be included "
            "(breakthrough curve + profile + fit metrics)."
        )

    st.caption(
        f"Selected mode: **{choice}**. "
        + ("Unavailable sections are automatically excluded." if len(options) < 5 else "")
    )

    if st.button("Generate PDF report", type="primary"):
        ai_narrative = ""
        ai_error = ""
        if ai_on and ai_settings.get("include_in_pdf", True):
            with st.spinner("Generating AI scientific report..."):
                ctx = build_report_context(
                    inputs, confidence, pred, lo, hi, residual_std, model,
                    wrc_data=wrc_data, batch_results=batch_results,
                    use_wrc_params=use_wrc_params,
                    overlay_train=overlay_train,
                    report_mode=report_mode,
                )
                try:
                    ai_narrative = generate_narrative(ctx, ai_settings)
                    if not ai_narrative.strip():
                        ai_error = (
                            "AI returned empty narrative. If using a reasoning model "
                            "(qwen3, deepseek-r1), increase Max tokens in Settings to 3000+ "
                            "or switch to llama3.1 / granite4.2:3b."
                        )
                        st.warning(ai_error)
                except Exception as e:
                    ai_error = f"AI narrative failed: {e}"
                    st.warning(ai_error)

        data = build_report_pdf(
            brand, inputs, confidence, pred, lo, hi, residual_std, model,
            wrc_data=wrc_data,
            batch_samples=batch_results,
            batch_preds=batch_preds,
            report_mode=report_mode,
            use_wrc_params=use_wrc_params,
            overlay_train=overlay_train,
            X_train=X_train,
            y_train=y_train,
            ai_settings=ai_settings,
            ai_narrative=ai_narrative,
            ai_error=ai_error,
            transport_state=transport_state,
        )
        st.download_button(
            label="⬇️ Download PDF",
            data=data,
            file_name=f"soil_report_{report_mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
        )