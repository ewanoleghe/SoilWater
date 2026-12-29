import os
import pandas as pd


# ─────────────────────────────────────────────────────────────
# Built-in contaminant database
#
# phase values:
#   "dissolved"   – dissolved solute (ADR model is valid)
#   "LNAPL"       – light non-aqueous phase liquid (oil, grease, crude)
#   "DNAPL"       – dense non-aqueous phase liquid (TCE, PCE)
#   "solid"       – solid particulate (e.g., mine tailings, fly ash)
#   "microplastic"– microplastic particle (1 µm – 5 mm)
#   "nanoparticle"– nanoparticle (< 1 µm)
#
# Fields:
#   kd               – linear sorption coefficient (cm³/g)
#   half_life_h      – first-order half-life (h) or None
#   note             – short description
#   phase            – phase category (see above)
#   particle_radius_um – radius in µm (particles only, else None)
#   attachment_k     – particle attachment/detachment rate (1/h), else 0
# ─────────────────────────────────────────────────────────────
BUILTIN_CONTAMINANTS = {
    # ── Dissolved solutes ───────────────────────────────────
    "Nitrate (NO3-)": {
        "kd": 0.0, "half_life_h": None, "note": "Conservative",
        "phase": "dissolved", "particle_radius_um": None, "attachment_k": 0.0,
    },
    "Chloride (Cl-)": {
        "kd": 0.0, "half_life_h": None, "note": "Conservative tracer",
        "phase": "dissolved", "particle_radius_um": None, "attachment_k": 0.0,
    },
    "Atrazine": {
        "kd": 1.5, "half_life_h": 2160, "note": "Herbicide, moderate sorption",
        "phase": "dissolved", "particle_radius_um": None, "attachment_k": 0.0,
    },
    "Glyphosate": {
        "kd": 50.0, "half_life_h": 720, "note": "Strong sorption",
        "phase": "dissolved", "particle_radius_um": None, "attachment_k": 0.0,
    },
    "Cadmium (Cd2+)": {
        "kd": 20.0, "half_life_h": None, "note": "Heavy metal, pH-dependent",
        "phase": "dissolved", "particle_radius_um": None, "attachment_k": 0.0,
    },
    "Lead (Pb2+)": {
        "kd": 100.0, "half_life_h": None, "note": "Heavy metal, very strong sorption",
        "phase": "dissolved", "particle_radius_um": None, "attachment_k": 0.0,
    },
    "PFOA": {
        "kd": 0.5, "half_life_h": None, "note": "PFAS, mobile",
        "phase": "dissolved", "particle_radius_um": None, "attachment_k": 0.0,
    },
    "TCE": {
        "kd": 0.3, "half_life_h": 4320, "note": "Chlorinated solvent (DNAPL)",
        "phase": "DNAPL", "particle_radius_um": None, "attachment_k": 0.0,
    },

    # ── NAPL (oil, grease, paint, crude) ───────────────────
    "Oil (LNAPL)": {
        "kd": 0.5, "half_life_h": None,
        "note": "LNAPL — dissolved-phase approximation only",
        "phase": "LNAPL", "particle_radius_um": None, "attachment_k": 0.0,
    },
    "Grease (LNAPL)": {
        "kd": 1.0, "half_life_h": None,
        "note": "LNAPL — very low solubility, ADR approximation",
        "phase": "LNAPL", "particle_radius_um": None, "attachment_k": 0.0,
    },
    "Paint thinner (LNAPL)": {
        "kd": 2.0, "half_life_h": 4320,
        "note": "LNAPL solvent — ADR approximation",
        "phase": "LNAPL", "particle_radius_um": None, "attachment_k": 0.0,
    },
    "Crude oil (LNAPL)": {
        "kd": 0.8, "half_life_h": None,
        "note": "Complex mixture — NAPL dissolution dominates",
        "phase": "LNAPL", "particle_radius_um": None, "attachment_k": 0.0,
    },

    # ── Solid particulates ─────────────────────────────────
    "Mine tailings (fine)": {
        "kd": 5.0, "half_life_h": None,
        "note": "Solid particulate — colloid-facilitated transport",
        "phase": "solid", "particle_radius_um": 5.0, "attachment_k": 0.05,
    },
    "Fly ash (fine)": {
        "kd": 10.0, "half_life_h": None,
        "note": "Solid particulate — colloid-facilitated transport",
        "phase": "solid", "particle_radius_um": 2.0, "attachment_k": 0.08,
    },
    "Clay colloids": {
        "kd": 3.0, "half_life_h": None,
        "note": "Natural colloid — mobile in macropores",
        "phase": "solid", "particle_radius_um": 0.5, "attachment_k": 0.03,
    },

    # ── Microplastics ──────────────────────────────────────
    "Microplastic (PE, 10 µm)": {
        "kd": 0.2, "half_life_h": None,
        "note": "Microplastic — low sorption, colloid-facilitated transport",
        "phase": "microplastic", "particle_radius_um": 5.0, "attachment_k": 0.02,
    },
    "Microplastic (PS, 50 µm)": {
        "kd": 0.1, "half_life_h": None,
        "note": "Microplastic — larger, more retention",
        "phase": "microplastic", "particle_radius_um": 25.0, "attachment_k": 0.01,
    },
    "Microplastic (PVC, 1 µm)": {
        "kd": 0.5, "half_life_h": None,
        "note": "Microplastic — small, high mobility",
        "phase": "microplastic", "particle_radius_um": 0.5, "attachment_k": 0.04,
    },

    # ── Nanoparticles ──────────────────────────────────────
    "Nanoplastic (PS, 100 nm)": {
        "kd": 0.1, "half_life_h": None,
        "note": "Nanoplastic — high mobility, low attachment",
        "phase": "nanoparticle", "particle_radius_um": 0.05, "attachment_k": 0.01,
    },
    "Nanoplastic (PET, 200 nm)": {
        "kd": 0.15, "half_life_h": None,
        "note": "Nanoplastic — moderate attachment",
        "phase": "nanoparticle", "particle_radius_um": 0.1, "attachment_k": 0.02,
    },
    "TiO2 nanoparticles": {
        "kd": 2.0, "half_life_h": None,
        "note": "Engineered nanoparticle — pH/ionic-strength dependent",
        "phase": "nanoparticle", "particle_radius_um": 0.025, "attachment_k": 0.03,
    },
    "Silver nanoparticles (AgNP)": {
        "kd": 5.0, "half_life_h": None,
        "note": "Engineered nanoparticle — antimicrobial, attachment varies",
        "phase": "nanoparticle", "particle_radius_um": 0.02, "attachment_k": 0.05,
    },
    "Microplastic-bound PFOA": {
        "kd": 8.0, "half_life_h": None,
        "note": "PFOA sorbed to microplastic — combined mobility",
        "phase": "microplastic", "particle_radius_um": 5.0, "attachment_k": 0.02,
    },
}

CONTAMINANT_CSV_COLUMNS = [
    "name", "kd", "half_life_h", "note",
    "phase", "particle_radius_um", "attachment_k",
]

VALID_PHASES = {"dissolved", "LNAPL", "DNAPL", "solid", "microplastic", "nanoparticle"}


def _parse_optional_float(val):
    if val is None:
        return None
    if isinstance(val, float) and pd.isna(val):
        return None
    s = str(val).strip()
    if s == "" or s.lower() in ("na", "nan", "none", "null"):
        return None
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def parse_contaminant_csv(source) -> dict:
    """
    Parse a contaminant property CSV.

    `source` can be a path, a file-like object, or bytes.

    Required columns: name, kd.
    Optional columns: half_life_h, note, phase, particle_radius_um, attachment_k.

    Returns {name: {"kd": float, "half_life_h": float|None, "note": str,
                    "phase": str, "particle_radius_um": float|None,
                    "attachment_k": float}}
    """
    df = pd.read_csv(source)
    missing = {"name", "kd"} - set(df.columns)
    if missing:
        raise ValueError(
            f"Contaminant CSV missing required column(s): {sorted(missing)}. "
            f"Expected: {CONTAMINANT_CSV_COLUMNS}"
        )

    out = {}
    for _, row in df.iterrows():
        name = str(row["name"]).strip()
        if not name:
            continue
        try:
            kd = float(row["kd"])
        except (TypeError, ValueError):
            raise ValueError(f"Invalid kd for '{name}': {row['kd']!r}")

        half_life = _parse_optional_float(row.get("half_life_h"))

        note = row.get("note", "")
        note = "" if pd.isna(note) else str(note)

        phase = row.get("phase", "dissolved")
        if phase is None or (isinstance(phase, float) and pd.isna(phase)):
            phase = "dissolved"
        phase = str(phase).strip().lower() or "dissolved"
        if phase not in VALID_PHASES:
            raise ValueError(
                f"Invalid phase '{phase}' for '{name}'. "
                f"Valid values: {sorted(VALID_PHASES)}"
            )

        particle_radius = _parse_optional_float(row.get("particle_radius_um"))
        attachment_k = _parse_optional_float(row.get("attachment_k"))
        attachment_k = attachment_k if attachment_k is not None else 0.0

        out[name] = {
            "kd": kd,
            "half_life_h": half_life,
            "note": note,
            "phase": phase,
            "particle_radius_um": particle_radius,
            "attachment_k": attachment_k,
        }

    if not out:
        raise ValueError("Contaminant CSV contained no valid rows.")
    return out


def merge_contaminants(*dicts) -> dict:
    """Later dicts override earlier ones by name."""
    merged = {}
    for d in dicts:
        if d:
            merged.update(d)
    return merged


def contaminant_template_csv() -> bytes:
    """Return a small template CSV as bytes for the upload button."""
    rows = [
        # Dissolved
        {"name": "Atrazine", "kd": 1.5, "half_life_h": 2160,
         "note": "Herbicide, moderate sorption", "phase": "dissolved",
         "particle_radius_um": "", "attachment_k": 0.0},
        # NAPL
        {"name": "MyOil", "kd": 0.5, "half_life_h": "",
         "note": "LNAPL — dissolved-phase approximation only",
         "phase": "LNAPL", "particle_radius_um": "", "attachment_k": 0.0},
        # Solid particulate
        {"name": "MyTailings", "kd": 5.0, "half_life_h": "",
         "note": "Solid particulate — colloid-facilitated transport",
         "phase": "solid", "particle_radius_um": 5.0, "attachment_k": 0.05},
        # Microplastic
        {"name": "MyMicroplastic", "kd": 0.2, "half_life_h": "",
         "note": "Microplastic — colloid-facilitated transport",
         "phase": "microplastic", "particle_radius_um": 5.0, "attachment_k": 0.02},
        # Nanoparticle
        {"name": "MyNanoparticle", "kd": 0.1, "half_life_h": "",
         "note": "Nanoparticle — high mobility",
         "phase": "nanoparticle", "particle_radius_um": 0.05, "attachment_k": 0.01},
    ]
    df = pd.DataFrame(rows)
    return df.to_csv(index=False).encode("utf-8")


# Backward-compatible alias
CONTAMINANTS = BUILTIN_CONTAMINANTS