import numpy as np
from scipy.special import erfc


# ─────────────────────────────────────────────────────────────
# Retardation
# ─────────────────────────────────────────────────────────────
def retardation_factor(kd, bulk_density, porosity):
    """R = 1 + (ρb/θ) * Kd  (linear sorption).  Floored at 1."""
    R = 1.0 + (bulk_density / porosity) * kd
    return max(R, 1.0)


# ─────────────────────────────────────────────────────────────
# Colloid / particle attachment
# ─────────────────────────────────────────────────────────────
def attachment_factor(attachment_k, attachment_capacity=1.0):
    """
    Simplified first-order attachment model for particles.

    attachment_k        : attachment rate (1/h)
    attachment_capacity : maximum retained fraction (default 1.0)

    The particle is retarded by 1 / (1 - f_attached) where
    f_attached = attachment_k / (attachment_k + 1.0), capped at
    attachment_capacity.
    """
    k = max(float(attachment_k), 0.0)
    if k <= 0:
        return 1.0
    f = k / (k + 1.0)
    f = min(f, attachment_capacity)
    return 1.0 / max(1.0 - f, 1e-6)


# ─────────────────────────────────────────────────────────────
# 1D advection-dispersion-retardation with first-order decay
# ─────────────────────────────────────────────────────────────
def adr_1d_analytic(x, t, v, D, R, lam=0.0, c0=1.0):
    """
    1D advection-dispersion-retardation with first-order decay
    (Ogata-Banks solution with decay).

    x   : distance (cm), scalar or array
    t   : time (h), scalar or array
    v   : pore-water velocity (cm/h)
    D   : dispersion coefficient (cm^2/h)
    R   : retardation factor (>= 1)
    lam : first-order decay rate (1/h)
    c0  : source concentration
    """
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    x, t = np.broadcast_arrays(x, t)

    R_eff = max(float(R), 1.0)
    v_eff = v / R_eff
    D_eff = D / R_eff
    decay = np.exp(-lam * t) if lam > 0 else 1.0

    t_safe = np.maximum(t, 1e-12)
    denom = 2.0 * np.sqrt(D_eff * t_safe + 1e-12)

    term1 = erfc((x - v_eff * t_safe) / denom)
    expo = np.clip(v_eff * x / D_eff, -700.0, 700.0)
    term2 = np.exp(expo) * erfc((x + v_eff * t_safe) / denom)

    return 0.5 * c0 * decay * (term1 + term2)


# ─────────────────────────────────────────────────────────────
# Particle / colloid transport
# ─────────────────────────────────────────────────────────────
def particle_transport_1d(x, t, v, D, attachment_k=0.0,
                          attachment_capacity=1.0, lam=0.0, c0=1.0):
    """
    Colloid-facilitated transport: particles move with pore water but
    are retarded by attachment/detachment.

    Returns (C_mobile, R_particle).
    """
    R_particle = attachment_factor(attachment_k, attachment_capacity)
    C = adr_1d_analytic(x, t, v, D, R_particle, lam, c0)
    return C, R_particle


# ─────────────────────────────────────────────────────────────
# Plume length / travel time
# ─────────────────────────────────────────────────────────────
def plume_length(t, v, R, lam=0.0, threshold=0.01, c0=1.0):
    """Approximate distance where C/C0 drops below `threshold`."""
    R_eff = max(float(R), 1.0)
    if lam > 0 and c0 > 0:
        t_eff = min(t, np.log(c0 / threshold) / lam)
    else:
        t_eff = t
    return v * t_eff / R_eff


def travel_time(distance, v, R):
    """Time for the front to reach `distance`."""
    R_eff = max(float(R), 1.0)
    return distance * R_eff / max(v, 1e-12)


# ─────────────────────────────────────────────────────────────
# Phase helpers
# ─────────────────────────────────────────────────────────────
def is_particulate_phase(phase: str) -> bool:
    """True for solid / microplastic / nanoparticle phases."""
    return phase in ("solid", "microplastic", "nanoparticle")


def is_napl_phase(phase: str) -> bool:
    """True for LNAPL / DNAPL phases."""
    return phase in ("LNAPL", "DNAPL")


def phase_advisory(phase: str) -> str:
    """
    Return a short advisory string for the phase.
    Used by the transport component to show a warning.
    """
    if phase == "dissolved":
        return "Dissolved solute — ADR model is directly applicable."
    if phase in ("LNAPL", "DNAPL"):
        return (
            f"{phase} — separate-phase liquid. The ADR model treats it as a "
            "dissolved solute; results are a screening-level approximation. "
            "Use a multiphase NAPL model for regulatory work."
        )
    if phase == "solid":
        return (
            "Solid particulate — colloid-facilitated transport. The particle "
            "moves with pore water and is retarded by attachment. "
            "Dissolution and resuspension are not modelled."
        )
    if phase == "microplastic":
        return (
            "Microplastic — colloid-facilitated transport with attachment. "
            "Size-dependent settling and biofilm effects are not modelled."
        )
    if phase == "nanoparticle":
        return (
            "Nanoparticle — high mobility; attachment depends strongly on "
            "pH and ionic strength. Retardation here is approximate."
        )
    return ""