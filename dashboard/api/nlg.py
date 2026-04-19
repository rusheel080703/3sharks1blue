"""
Phase 7e — Gemini NLG: natural-language hazard report generation.

On each hypoxia alert, calls Gemini to produce a 72-hour marine hazard
report written for a commercial fishery lead.

Requires GEMINI_API_KEY in .env.
"""
import os
import textwrap
from typing import Optional

import google.generativeai as genai

_configured = False


def _configure():
    global _configured
    if not _configured:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not set in environment.")
        genai.configure(api_key=api_key)
        _configured = True


def generate_hazard_report(
    alert: dict,
    zone_name: Optional[str] = None,
) -> str:
    """
    Generate a 72-hour marine hazard report from an alert dict.

    Args:
        alert:     the alert JSON written by trigger_inference Lambda
        zone_name: optional human-readable zone name (e.g. "CCE2 Mooring Zone")

    Returns:
        Natural-language report string (2–3 paragraphs).
    """
    try:
        _configure()
    except RuntimeError as e:
        return f"[NLG unavailable: {e}]"

    lat = alert.get("worst_zone", {}).get("lat") or alert.get("cce_location", {}).get("lat", "unknown")
    lon = alert.get("worst_zone", {}).get("lon") or alert.get("cce_location", {}).get("lon", "unknown")
    pred_do_umol = alert.get("predicted_min_do_umol")
    pred_do_mgl = alert.get("predicted_min_do_mgl")
    cce_do = alert.get("cce_current_do_umol")
    severity = alert.get("severity", "MEDIUM")
    hypoxia_count = alert.get("hypoxia_node_count", 1)
    total_nodes = alert.get("total_node_count", 1)
    zone_label = zone_name or f"({lat:.2f}°N, {abs(lon):.2f}°W)" if isinstance(lat, float) else "the affected zone"

    prompt = textwrap.dedent(f"""
        You are a marine hazard analyst writing a 72-hour advisory for commercial fishing fleet operators
        in the California Current / Gulf of Mexico region.

        Write a clear, actionable hazard report based on the following model prediction. Use plain English
        that a fishery manager — not a scientist — can act on immediately. The report should be 3 short
        paragraphs: (1) current situation, (2) 72-hour forecast and affected area, (3) recommended actions.
        Do not use bullet points. Do not exceed 250 words.

        --- Prediction data ---
        Zone: {zone_label}
        Severity: {severity}
        Current measured DO (CCE mooring): {cce_do:.1f} μmol/kg ({round(cce_do * 0.032, 2) if cce_do else 'N/A'} mg/L)
        Model-predicted DO in 72 hours: {pred_do_umol:.1f} μmol/kg ({pred_do_mgl} mg/L)
        Hypoxia threshold: 62.5 μmol/kg (2.0 mg/L)
        Affected prediction nodes: {hypoxia_count} of {total_nodes} monitored locations
        Alert type: HYPOXIA (low dissolved oxygen — marine life stress / mortality risk)
        ---

        Write the report now.
    """).strip()

    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return (
            f"HYPOXIA ALERT — {severity} severity at {zone_label}.\n\n"
            f"Predicted dissolved oxygen: {pred_do_mgl} mg/L (threshold: 2.0 mg/L).\n"
            f"{hypoxia_count} of {total_nodes} monitored zones affected.\n\n"
            f"Recommend redirecting vessels. [Full NLG report unavailable: {e}]"
        )


def generate_status_summary(predictions: list[dict]) -> str:
    """
    Generate a brief overall ocean status summary from current predictions.
    Used on the dashboard sidebar when no active alert is present.
    """
    try:
        _configure()
    except RuntimeError:
        return "Ocean status monitoring active. No active hypoxia alerts."

    if not predictions:
        return "No prediction data available for the current period."

    do_values = [p["predicted_do_umol"] for p in predictions if p.get("predicted_do_umol")]
    if not do_values:
        return "Prediction data loaded. DO levels within normal range."

    import statistics
    avg_do = statistics.mean(do_values)
    min_do = min(do_values)
    hypoxic = sum(1 for v in do_values if v < 62.5)

    prompt = textwrap.dedent(f"""
        You are a marine conditions analyst. Write a single concise paragraph (max 80 words)
        summarizing current ocean oxygen conditions for fishing fleet operators.

        Data: {len(do_values)} monitored zones, average predicted DO = {avg_do:.1f} μmol/kg,
        minimum = {min_do:.1f} μmol/kg, {hypoxic} zones below hypoxia threshold (62.5 μmol/kg).

        If all values are normal (above threshold), say so reassuringly.
        If some zones are borderline, note the caution.
    """).strip()

    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception:
        status = "normal" if hypoxic == 0 else f"caution — {hypoxic} zones near hypoxia threshold"
        return (f"Current ocean status: {status}. "
                f"Average predicted DO: {avg_do:.1f} μmol/kg across {len(do_values)} zones.")
