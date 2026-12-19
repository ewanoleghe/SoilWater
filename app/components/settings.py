import os
import yaml
import streamlit as st

from soil_hydraulics.ai_agents import test_connection, list_ollama_models

SETTINGS_PATH = "config/ai_settings.yaml"


def load_ai_settings():
    if "ai_settings" in st.session_state:
        return st.session_state.ai_settings

    defaults = {
        "provider": "none",
        "base_url": "http://localhost:11434",
        "model": "llama3.1",
        "api_key": "",
        "temperature": 0.2,
        "max_tokens": 2500,
        "include_in_pdf": True,
        "system_prompt": "",
    }
    if os.path.exists(SETTINGS_PATH):
        try:
            with open(SETTINGS_PATH) as f:
                loaded = yaml.safe_load(f) or {}
            defaults.update(loaded)
        except Exception:
            pass
    st.session_state.ai_settings = defaults
    return defaults


def save_ai_settings(settings: dict):
    os.makedirs("config", exist_ok=True)
    with open(SETTINGS_PATH, "w") as f:
        yaml.safe_dump(settings, f, sort_keys=False)
    st.session_state.ai_settings = settings


def _render_provider_guide(provider: str):
    """Right-column configuration guide for the selected provider."""
    if provider == "none":
        st.markdown("**Standard report (no AI)**")
        st.markdown(
            "- No external agent is called.\n"
            "- PDF includes tables, 2D/3D plots, and calibration notes only.\n"
            "- Best if you want full offline reproducibility."
        )

    elif provider == "ollama":
        st.markdown("**How to configure Ollama**")
        st.code(
            "1. Install Ollama:\n"
            "   https://ollama.com/download\n\n"
            "2. Pull a model:\n"
            "   ollama pull llama3.1:8b\n\n"
            "3. Ensure Ollama is running:\n"
            "   ollama serve\n\n"
            "4. Keep Base URL:\n"
            "   http://localhost:11434\n\n"
            "5. Set Max tokens to 2500+",
            language="bash",
        )
        st.caption(
            "Recommended models for scientific writing:\n"
            "- **llama3.1:8b** — fast, non-thinking, reliable\n"
            "- **mistral-small3.2:24b** — stronger prose, needs ~24 GB VRAM\n"
            "- Avoid reasoning models (`qwen3`, `phi4-mini-reasoning`) unless Max tokens ≥ 3000"
        )

    elif provider == "openai":
        st.markdown("**How to configure OpenAI / compatible**")
        st.markdown(
            "1. Create an API key at https://platform.openai.com/api-keys\n"
            "2. Paste the key in **API Key** on the left.\n"
            "3. Keep Base URL:\n"
            "   `https://api.openai.com/v1`\n"
            "   (or your OpenAI-compatible endpoint URL)\n"
            "4. Recommended models:\n"
            "   - `gpt-4o-mini` (cheap, fast)\n"
            "   - `gpt-4.1` / `gpt-4o` (best quality)\n"
            "5. Set Max tokens to **2000–3000**."
        )

    elif provider == "gemini":
        st.markdown("**How to configure Google Gemini**")
        st.markdown(
            "1. Get an API key from Google AI Studio:\n"
            "   https://aistudio.google.com/apikey\n"
            "2. Paste the key in **API Key** on the left.\n"
            "3. Recommended models:\n"
            "   - `gemini-2.0-flash` (fast, low cost)\n"
            "   - `gemini-2.5-pro` (higher quality)\n"
            "4. Set Max tokens to **2000–3000**."
        )


def render_settings_page(brand):
    with st.container(border=True):
        st.title("⚙️ Settings — AI Report Agent")
        st.markdown(
            "Configure an AI agent to write a **full scientific report** (Summary, Methodology, "
            "Results, Analysis, Conclusion) for your PDF. This is **optional**: if set to *None*, "
            "the standard report is generated without AI text."
        )
        st.info(
            "**Privacy note:** Only the numerical summary context (inputs, predicted Ksat, "
            "PI bounds, fitted WRC parameters) is sent to the selected provider. Raw time-series "
            "arrays are not sent. For unpublished lab data, prefer **Ollama (local)**."
        )

    settings = load_ai_settings()

    with st.container(border=True):
        st.markdown("#### Provider Configuration")
        left, right = st.columns([3, 2])

        with left:
            provider = st.selectbox(
                "AI Provider",
                options=["none", "ollama", "openai", "gemini"],
                format_func=lambda x: {
                    "none": "None — standard report only",
                    "ollama": "Ollama (local)",
                    "openai": "OpenAI / ChatGPT / OpenAI-compatible",
                    "gemini": "Google Gemini",
                }[x],
                index=["none", "ollama", "openai", "gemini"].index(settings.get("provider", "none")),
                key="ai_provider_select",
            )
            settings["provider"] = provider

            if provider == "ollama":
                base_url = st.text_input(
                    "Ollama Base URL",
                    value=settings.get("base_url", "http://localhost:11434"),
                    key="ollama_base_url",
                )
                settings["base_url"] = base_url

                if st.button("🔍 Refresh local Ollama models", key="ollama_refresh_btn"):
                    models = list_ollama_models(base_url)
                    if models:
                        st.session_state.ollama_models = models
                        st.success(f"Found {len(models)} local model(s).")
                    else:
                        st.warning("No models found or Ollama is not running.")

                models = st.session_state.get("ollama_models") or list_ollama_models(base_url)
                if models:
                    default_model = settings.get("model", models[0])
                    idx = models.index(default_model) if default_model in models else 0
                    settings["model"] = st.selectbox("Model", options=models, index=idx, key="ollama_model")
                else:
                    settings["model"] = st.text_input(
                        "Model (manual)", value=settings.get("model", "llama3.1"), key="ollama_model_manual"
                    )

                st.caption(
                    "⚠️ Reasoning models (`qwen3`, `deepseek-r1`) spend tokens on hidden thinking. "
                    "The app sends `think: false`, but if you still get empty output, increase Max tokens to 3000+ "
                    "or switch to **llama3.1:8b / mistral-small3.2:24b**."
                )

            elif provider == "openai":
                settings["base_url"] = st.text_input(
                    "Base URL (optional, for OpenAI-compatible endpoints)",
                    value=settings.get("base_url", "https://api.openai.com/v1"),
                    key="openai_base_url",
                )
                settings["api_key"] = st.text_input(
                    "API Key",
                    value=settings.get("api_key", "") or os.getenv("OPENAI_API_KEY", ""),
                    type="password",
                    key="openai_api_key",
                )
                settings["model"] = st.text_input(
                    "Model",
                    value=settings.get("model", "gpt-4o-mini"),
                    key="openai_model",
                )

            elif provider == "gemini":
                settings["api_key"] = st.text_input(
                    "API Key",
                    value=settings.get("api_key", "") or os.getenv("GEMINI_API_KEY", ""),
                    type="password",
                    key="gemini_api_key",
                )
                settings["model"] = st.text_input(
                    "Model",
                    value=settings.get("model", "gemini-2.0-flash"),
                    key="gemini_model",
                )

        with right:
            with st.container(border=True):
                st.markdown("#### 📘 Configuration Guide")
                _render_provider_guide(settings.get("provider", "none"))

    with st.container(border=True):
        st.markdown("#### Narrative Controls")
        c1, c2 = st.columns(2)
        with c1:
            settings["temperature"] = st.slider(
                "Temperature", 0.0, 1.0, float(settings.get("temperature", 0.2)), 0.05,
                key="ai_temperature",
            )
        with c2:
            settings["max_tokens"] = st.number_input(
                "Max tokens", 400, 6000, int(settings.get("max_tokens", 2500)), 100,
                key="ai_max_tokens",
                help="Use 3000–4000 for reasoning/thinking models like qwen3 or deepseek-r1.",
            )

        settings["include_in_pdf"] = st.checkbox(
            "Include AI narrative in the generated PDF report",
            value=bool(settings.get("include_in_pdf", True)),
            key="ai_include_in_pdf",
        )

        with st.expander("Advanced: custom system prompt"):
            settings["system_prompt"] = st.text_area(
                "System Prompt (leave blank for default full scientific report prompt)",
                value=settings.get("system_prompt", ""),
                height=160,
                key="ai_system_prompt",
            )

    with st.container(border=True):
        b1, b2 = st.columns(2)
        with b1:
            if st.button("🔌 Test Connection", use_container_width=True):
                ok, msg = test_connection(settings)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)
        with b2:
            if st.button("💾 Save Settings", type="primary", use_container_width=True):
                save_ai_settings(settings)
                st.success(f"Settings saved to `{SETTINGS_PATH}`.")

        st.caption(
            "Note: API keys saved to YAML are stored in plain text. Use environment variables "
            "(`OPENAI_API_KEY`, `GEMINI_API_KEY`) in shared environments."
        )

    return settings