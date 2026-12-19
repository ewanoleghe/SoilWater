import os
import yaml
from PIL import Image
import streamlit as st

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _resolve(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)


def load_branding(path="config/branding.yaml"):
    with open(_resolve(path)) as f:
        return yaml.safe_load(f)


def render_header(brand):
    logo_path = _resolve(brand["logo_path"])
    if not os.path.exists(logo_path):
        st.warning(f"Logo not found at: {logo_path}")
        logo = None
    else:
        logo = Image.open(logo_path)

    col_logo, col_title = st.columns([1, 6])
    with col_logo:
        if logo is not None:
            st.image(logo, width=90)
    with col_title:
        st.markdown(
            f'<p class="brand-title">{brand["app_name"]}</p>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<p class="brand-tagline">{brand["tagline"]}</p>',
            unsafe_allow_html=True,
        )
    return logo


def inject_css(brand):
    st.markdown(f"""
    <style>
        .stApp header {{background-color: {brand['primary_color']}10;}}
        .brand-title {{
            font-size: 2.2rem; font-weight: 700;
            color: {brand['primary_color']};
            margin-bottom: 0;
        }}
        .brand-tagline {{
            font-size: 1rem; color: #555;
            margin-top: 0; margin-bottom: 1.5rem;
        }}
    </style>
    """, unsafe_allow_html=True)