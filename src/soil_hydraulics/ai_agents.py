import json
import os
import re
import requests

DEFAULT_SYSTEM_PROMPT = """You are a senior soil physicist and hydrologist writing a formal scientific report interpreting the results of a machine-learning soil hydraulic property prediction.

Use ONLY the numbers and names provided in the supplied JSON context. Never invent, guess, or extrapolate numerical values. If a value is missing, state "not available".

Write the report in clean, formal scientific prose using these exact section headings:

1. Executive Summary
- State the purpose of the assessment, the main predicted Ksat (cm/h) with its prediction interval, and the key finding about soil texture and hydraulic behavior.

2. Materials and Input Data
- Summarize the active soil properties (sand, silt, clay, bulk density, water content, and any active om/ph/ec).
- Mention texture class implication (e.g., sandy loam, clay loam) based strictly on the supplied sand/silt/clay percentages.
- If batch samples are present, summarize sample count, texture range, and highlight key samples.
- If water retention treatments are present, list the treatments and fitted van Genuchten parameters (theta_r, theta_s, alpha, n).

3. Methodology
- Describe the model: stacked ensemble of Random Forest, XGBoost, and LightGBM.
- Mention whether Ksat was modeled on a log10 scale and back-transformed to cm/h.
- Explain the prediction intervals (nominal confidence level and residual standard deviation).
- Explain that hydraulic conductivity K(h) curves were computed using the Mualem-van Genuchten model, and note whether fitted WRC parameters were used.

4. Results
- Report the predicted Ksat (cm/h) and the lower/upper prediction interval bounds.
- Describe the K(h) curve behavior: near-saturated K(h) vs high suction, and the width of the uncertainty band.
- For batch/treatment results, compare Ksat and hydraulic behavior across samples/treatments.
- For WRC treatments, discuss differences in theta_s, alpha, and n (e.g., which treatments retain more water or drain faster).

5. Analysis and Interpretation
- Connect texture (sand/silt/clay) and bulk density/organic matter/pH/EC to the predicted Ksat and retention behavior.
- Explain the practical meaning of the prediction interval width (confidence vs uncertainty).
- If multiple treatments or samples exist, discuss which show higher conductivity or water retention and why.
- Note whether training data points were overlaid on the 3D surface for validation.

6. Limitations and Recommendations
- State clearly that predictions are valid only within the training feature ranges and that extrapolation is unreliable.
- Mention any excluded/unknown properties (om, ph, ec) and their effect on uncertainty.
- Recommend local field/lab verification before engineering or regulatory use.

7. Conclusion
- Provide 3–5 clear concluding statements summarizing the predicted hydraulic behavior, key drivers, and recommended next steps.

Formatting rules:
- Write in continuous scientific paragraphs under each heading (bullet points allowed only in Conclusion or Recommendations).
- Be concise but complete (approximately 500 to 900 words unless max_tokens limits otherwise).
- Use plain ASCII text only: theta_r, theta_s, alpha, n, Ksat (cm/h), suction |h| (cm). Do NOT use Greek symbols, smart quotes, Unicode dashes, or non-breaking spaces.
- Always put a single plain ASCII space around "=" and between numbers and units (e.g., "sand = 40.0%", "Ksat = 2.088 cm/h").
- Do NOT output chain-of-thought or <think> tags.
"""


def _strip_thinking(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"^.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def build_report_context(
    inputs,
    confidence,
    pred,
    lo,
    hi,
    residual_std,
    model,
    wrc_data=None,
    batch_results=None,
    use_wrc_params=False,
    overlay_train=False,
    report_mode="full",
):
    ctx = {
        "report_mode": report_mode,
        "confidence_level": float(confidence),
        "model_info": {
            "algorithm": "Stacked ensemble (RandomForest + XGBoost + LightGBM)",
            "log10_target_transform": bool(getattr(model, "use_log_target", False)),
            "residual_std": round(float(residual_std), 4),
        },
        "single_sample": {
            "inputs": {
                k: (round(float(v), 4) if isinstance(v, (int, float)) else v)
                for k, v in inputs.items()
                if v is not None
            },
            "ksat_pred_cm_h": round(float(pred), 4),
            "pi_lower_cm_h": round(float(lo), 4),
            "pi_upper_cm_h": round(float(hi), 4),
            "active_features": [k for k, v in inputs.items() if v is not None],
        },
        "plot_options": {
            "use_fitted_wrc_params_for_k_curve": bool(use_wrc_params),
            "overlay_training_points_on_3d": bool(overlay_train),
        },
    }

    if batch_results:
        b_list = []
        for r in batch_results[:25]:
            f = r.get("features", {})
            b_list.append({
                "name": r.get("name"),
                "matched_wrc": r.get("treatment_display") or r.get("treatment_key"),
                "sand": f.get("sand"),
                "silt": f.get("silt"),
                "clay": f.get("clay"),
                "bd": f.get("bd"),
                "wc": f.get("wc"),
                "ksat_cm_h": round(float(r["pred"]), 4),
                "pi_lower_cm_h": round(float(r["lo"]), 4),
                "pi_upper_cm_h": round(float(r["hi"]), 4),
            })
        ctx["batch_summary"] = {
            "n_samples": len(batch_results),
            "samples_truncated_to": len(b_list),
            "samples": b_list,
        }

    if wrc_data is not None and wrc_data.get("treatments"):
        tr_list = []
        for key, tr in wrc_data["treatments"].items():
            tr_list.append({
                "treatment": tr.get("display_name", key),
                "theta_r": round(float(tr["theta_r"]), 4),
                "theta_s": round(float(tr["theta_s"]), 4),
                "alpha_1_cm": round(float(tr["alpha"]), 4),
                "n": round(float(tr["n"]), 3),
                "used_for_k_curve": bool(use_wrc_params),
            })
        ctx["water_retention_treatments"] = tr_list

    return ctx


def test_connection(settings: dict) -> tuple[bool, str]:
    provider = settings.get("provider", "none")
    if provider == "none":
        return True, "AI interpretation disabled (standard report)."
    try:
        if provider == "ollama":
            base = settings.get("base_url", "http://localhost:11434").rstrip("/")
            r = requests.get(f"{base}/api/tags", timeout=5)
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", [])]
            return True, f"Ollama reachable. Models: {', '.join(models[:8]) or 'none'}"
        if provider == "openai":
            api_key = settings.get("api_key") or os.getenv("OPENAI_API_KEY", "")
            if not api_key:
                return False, "Missing OpenAI API key."
            base = settings.get("base_url", "https://api.openai.com/v1").rstrip("/")
            r = requests.get(
                f"{base}/models",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=10,
            )
            r.raise_for_status()
            return True, "OpenAI-compatible endpoint reachable."
        if provider == "gemini":
            api_key = settings.get("api_key") or os.getenv("GEMINI_API_KEY", "")
            if not api_key:
                return False, "Missing Gemini API key."
            model = settings.get("model", "gemini-2.0-flash")
            r = requests.get(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}?key={api_key}",
                timeout=10,
            )
            r.raise_for_status()
            return True, f"Gemini model '{model}' reachable."
        return False, f"Unknown provider: {provider}"
    except Exception as e:
        return False, f"Connection failed: {e}"


def list_ollama_models(base_url="http://localhost:11434"):
    try:
        base = base_url.rstrip("/")
        r = requests.get(f"{base}/api/tags", timeout=4)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


def generate_narrative(context: dict, settings: dict) -> str:
    provider = settings.get("provider", "none")
    if provider == "none":
        return ""

    system_prompt = settings.get("system_prompt") or DEFAULT_SYSTEM_PROMPT
    max_tokens = int(settings.get("max_tokens", 2500))
    temperature = float(settings.get("temperature", 0.2))
    user_msg = (
        "Write the full scientific report interpreting this soil hydraulic property assessment.\n"
        "Follow the required section headings and use ONLY the JSON context below.\n\n"
        f"Context JSON:\n{json.dumps(context, indent=2)}"
    )

    if provider == "ollama":
        base = settings.get("base_url", "http://localhost:11434").rstrip("/")
        r = requests.post(
            f"{base}/api/chat",
            json={
                "model": settings.get("model", "llama3.1"),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                "stream": False,
                "think": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                    "num_ctx": 8192,
                },
            },
            timeout=300,
        )
        r.raise_for_status()
        data = r.json()
        raw = data.get("message", {}).get("content", "")
        cleaned = _strip_thinking(raw)

        if not cleaned.strip():
            done_reason = data.get("done_reason", "unknown")
            raise RuntimeError(
                f"Ollama returned empty content (done_reason={done_reason}). "
                "If using a reasoning model (qwen3, deepseek-r1), set Max tokens to 3000+ "
                "in Settings, or switch to llama3.1:8b / mistral / gemma."
            )
        return cleaned

    if provider == "openai":
        api_key = settings.get("api_key") or os.getenv("OPENAI_API_KEY", "")
        base = settings.get("base_url", "https://api.openai.com/v1").rstrip("/")
        r = requests.post(
            f"{base}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.get("model", "gpt-4o-mini"),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=180,
        )
        r.raise_for_status()
        raw = r.json()["choices"][0]["message"]["content"]
        return _strip_thinking(raw)

    if provider == "gemini":
        api_key = settings.get("api_key") or os.getenv("GEMINI_API_KEY", "")
        model = settings.get("model", "gemini-2.0-flash")
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
            json={
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"parts": [{"text": user_msg}]}],
                "generationConfig": {
                    "temperature": temperature,
                    "maxOutputTokens": max_tokens,
                },
            },
            timeout=180,
        )
        r.raise_for_status()
        data = r.json()
        try:
            raw = data["candidates"][0]["content"]["parts"][0]["text"]
        except Exception:
            raw = ""
        return _strip_thinking(raw)

    return ""