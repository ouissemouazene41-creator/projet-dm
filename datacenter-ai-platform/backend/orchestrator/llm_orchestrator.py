"""
Central LLM Orchestrator for the Data Center Multi-Agent AI Platform.

Windows / ProactorEventLoop fix
--------------------------------
On Python 3.13 on Windows, asyncio.ProactorEventLoop blocks on
socket-level operations in a sandboxed environment. The orchestrator
therefore uses a SelectorEventLoop for the LLM HTTP call, with an
automatic synchronous fallback when no API key is set.


Receives live outputs from:
  1. CNN Thermal Monitor (ASHRAE 4-class classification + 16x16 thermal map)
  2. LSTM Workload Forecaster (CPU % time-series prediction + spike detection)
  3. Random Forest HVAC Optimizer (Cooling power + Chiller/AHU optimization)

Detects inter-agent conflicts, enforces ASHRAE TC 9.9 data center safety first,
produces a unified decision + prioritized energy-saving recommendations, and
explains everything in natural language via an LLM API (OpenAI / Gemini /
OpenAI-compatible) with an automatic deterministic fallback engine.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any, Dict, List, Optional

import httpx

# Windows: force SelectorEventLoop so the orchestrator can create its own
# loop without blocking on ProactorEventLoop's IOCP initialisation.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


class CentralLLMOrchestrator:
    """Central reasoning & arbitration layer over CNN, LSTM, and Random Forest."""

    def __init__(self) -> None:
        self.provider = os.getenv("LLM_PROVIDER", "openai").lower()
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.openai_base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini" if self.provider == "openai" else "gemini-2.0-flash")

    def _has_live_llm(self) -> bool:
        if self.provider == "gemini" and self.gemini_api_key:
            return True
        if self.provider != "gemini" and self.openai_api_key:
            return True
        return False

    def _detect_conflicts_and_arbitrate(
        self,
        cnn: Dict[str, Any],
        lstm: Dict[str, Any],
        rf: Dict[str, Any],
        datacenter: Dict[str, Any],
    ) -> Dict[str, Any]:
        cls_idx = cnn["predicted_class_index"]
        max_temp = cnn["thermal_stats"]["max_temp_c"]
        mean_temp = cnn["thermal_stats"]["mean_temp_c"]
        hotspot_loc = cnn["thermal_stats"]["hotspot_location"]

        curr_cpu = lstm["current_cpu_pct"]
        peak_cpu = lstm["predicted_peak_cpu_pct"]
        spike = lstm["spike_detected"]

        rf_rec_chiller = rf["recommended_chiller_pct"]
        rf_rec_ahu = rf["recommended_ahu_pct"]
        curr_chiller = rf["current_chiller_pct"]
        curr_ahu = rf["current_ahu_pct"]
        rf_saving_pct = rf["estimated_saving_pct"]
        rf_opt_kw = rf["optimized_power_kw"]
        rf_curr_kw = rf["current_power_kw"]

        conflicts: List[Dict[str, Any]] = []
        safety_override = False

        # Conflict 1: RF wants to reduce cooling while CNN sees Hotspot / Critical Overheat
        if cls_idx >= 2 and (rf_rec_chiller < curr_chiller or rf_rec_ahu < curr_ahu):
            conflicts.append(
                {
                    "id": "CONFLICT_THERMAL_VS_ENERGY",
                    "severity": "critical" if cls_idx == 3 else "high",
                    "agents_involved": ["CNN Thermal Monitor", "Random Forest HVAC"],
                    "description": (
                        f"Random Forest recommends lowering HVAC (Chiller {curr_chiller}%->{rf_rec_chiller}%, "
                        f"AHU {curr_ahu}%->{rf_rec_ahu}%) for {rf_saving_pct:.1f}% energy savings, "
                        f"but CNN detected '{cnn['predicted_class']}' with peak {max_temp}°C at rack "
                        f"({hotspot_loc['row']}, {hotspot_loc['col']})."
                    ),
                    "resolution": "Safety-first override: Reject aggressive cooling reduction; boost localized airflow/chiller capacity.",
                }
            )
            safety_override = True

        # Conflict 2: RF reduces cooling while LSTM forecasts an imminent CPU spike
        if spike and (rf_rec_chiller < curr_chiller - 3 or rf_rec_ahu < curr_ahu - 3):
            conflicts.append(
                {
                    "id": "CONFLICT_WORKLOAD_SURGE_VS_HVAC",
                    "severity": "medium",
                    "agents_involved": ["LSTM Workload Forecaster", "Random Forest HVAC"],
                    "description": (
                        f"LSTM forecasts CPU workload surging to {peak_cpu:.1f}% (from {curr_cpu:.1f}%), "
                        f"which will raise rack heat output, conflicting with Random Forest's immediate cooling reduction."
                    ),
                    "resolution": "Pre-emptive thermal buffering: Hold or slightly pre-cool AHU before CPU peak arrives.",
                }
            )
            safety_override = True

        # Conflict 3: Overcooling detected by CNN (<22°C) with high current HVAC power
        if cls_idx == 0 and curr_chiller > 55:
            conflicts.append(
                {
                    "id": "CONFLICT_OVERCOOLING_WASTE",
                    "severity": "low",
                    "agents_involved": ["CNN Thermal Monitor", "Random Forest HVAC"],
                    "description": (
                        f"CNN classifies room as '{cnn['predicted_class']}' (mean {mean_temp}°C), "
                        f"indicating overcooling while Chiller runs at {curr_chiller}% ({rf_curr_kw:.1f} kW)."
                    ),
                    "resolution": "Safe to aggressively apply Random Forest's energy-saving setpoints.",
                }
            )

        # Unified Decision Arbitration (Safety First!)
        if cls_idx == 3:
            action_mode = "EMERGENCY_COOLING"
            priority_level = "CRITICAL"
            target_chiller = min(98.0, max(curr_chiller + 18.0, 88.0))
            target_ahu = min(98.0, max(curr_ahu + 20.0, 90.0))
            expected_kw = round(rf_curr_kw * 1.12, 2)
            expected_saving_pct = 0.0
            summary_headline = "Emergency Cooling Override: Critical Overheat Detected (>32°C)"
        elif cls_idx == 2:
            action_mode = "SAFETY_THERMAL_MITIGATION"
            priority_level = "HIGH"
            target_chiller = min(90.0, max(curr_chiller + 8.0, rf_rec_chiller + 12.0))
            target_ahu = min(95.0, max(curr_ahu + 12.0, rf_rec_ahu + 15.0))
            expected_kw = round(rf_curr_kw * 1.03, 2)
            expected_saving_pct = 0.0
            summary_headline = "Safety Override: Localized Hotspot Mitigation Active"
        elif spike:
            action_mode = "PREEMPTIVE_COOLING"
            priority_level = "MEDIUM"
            target_chiller = round(max(rf_rec_chiller, curr_chiller - 2.0), 1)
            target_ahu = round(max(rf_rec_ahu + 6.0, curr_ahu), 1)
            expected_kw = round((rf_curr_kw + rf_opt_kw) / 2.0, 2)
            expected_saving_pct = round(max(0.0, (rf_curr_kw - expected_kw) / rf_curr_kw * 100.0), 2)
            summary_headline = "Pre-emptive Thermal Buffering for Forecasted CPU Spike"
        elif cls_idx == 0:
            action_mode = "OVERCOOLING_REDUCTION"
            priority_level = "OPTIMAL"
            target_chiller = rf_rec_chiller
            target_ahu = rf_rec_ahu
            expected_kw = rf_opt_kw
            expected_saving_pct = rf_saving_pct
            summary_headline = f"Aggressive Energy Optimization: Eliminating Overcooling (-{rf_saving_pct:.1f}% kW)"
        else:
            action_mode = "SAFE_OPTIMIZE"
            priority_level = "NORMAL"
            target_chiller = rf_rec_chiller
            target_ahu = rf_rec_ahu
            expected_kw = rf_opt_kw
            expected_saving_pct = rf_saving_pct
            summary_headline = f"Balanced ASHRAE Optimization: Saving {rf_saving_pct:.1f}% Cooling Power"

        recommendations = self._build_recommendations(
            cnn, lstm, rf, action_mode, target_chiller, target_ahu, expected_saving_pct
        )

        alerts = []
        if cls_idx == 3:
            alerts.append(
                {
                    "id": "ALT-CNN-CRIT",
                    "source": "CNN Thermal Monitor",
                    "severity": "critical",
                    "message": f"Critical overheat ({max_temp}°C) at rack ({hotspot_loc['row']}, {hotspot_loc['col']}).",
                }
            )
        elif cls_idx == 2:
            alerts.append(
                {
                    "id": "ALT-CNN-WARN",
                    "source": "CNN Thermal Monitor",
                    "severity": "warning",
                    "message": f"Hotspot alert ({max_temp}°C) across {cnn['thermal_stats']['hotspot_cells_count']} grid cells.",
                }
            )
        if spike:
            alerts.append(
                {
                    "id": "ALT-LSTM-SPIKE",
                    "source": "LSTM Workload Forecaster",
                    "severity": "warning",
                    "message": f"Predicted CPU surge to {peak_cpu:.1f}% (+{lstm['cpu_delta_pct']:.1f}%).",
                }
            )
        if rf["current_temp_dev"] > rf["dev_safety_limit"]:
            alerts.append(
                {
                    "id": "ALT-RF-DEV",
                    "source": "Random Forest HVAC",
                    "severity": "warning",
                    "message": f"Temperature deviation {rf['current_temp_dev']:.2f}°C exceeds safety limit {rf['dev_safety_limit']:.2f}°C.",
                }
            )

        return {
            "action_mode": action_mode,
            "priority_level": priority_level,
            "safety_override_active": safety_override,
            "summary_headline": summary_headline,
            "target_chiller_pct": round(target_chiller, 1),
            "target_ahu_pct": round(target_ahu, 1),
            "expected_cooling_power_kw": expected_kw,
            "expected_saving_pct": expected_saving_pct,
            "conflicts": conflicts,
            "conflicts_count": len(conflicts),
            "alerts": alerts,
            "recommendations": recommendations,
            "datacenter_context": datacenter,
        }

    def _build_recommendations(
        self,
        cnn: Dict[str, Any],
        lstm: Dict[str, Any],
        rf: Dict[str, Any],
        action_mode: str,
        target_chiller: float,
        target_ahu: float,
        saving_pct: float,
    ) -> List[Dict[str, Any]]:
        recs: List[Dict[str, Any]] = []
        loc = cnn["thermal_stats"]["hotspot_location"]

        if action_mode in ("EMERGENCY_COOLING", "SAFETY_THERMAL_MITIGATION"):
            recs.append(
                {
                    "id": "REC-01",
                    "title": f"Increase Chiller to {target_chiller:.1f}% & AHU to {target_ahu:.1f}%",
                    "category": "Thermal Safety",
                    "priority": "Critical" if action_mode == "EMERGENCY_COOLING" else "High",
                    "impact_kw": round(rf["current_power_kw"] * 0.05, 2),
                    "impact_pct": 0.0,
                    "rationale": f"CNN detected {cnn['predicted_class']} (max {cnn['thermal_stats']['max_temp_c']}°C at rack [{loc['row']},{loc['col']}]). Safety overrides energy saving.",
                    "status": "Recommended",
                }
            )
            recs.append(
                {
                    "id": "REC-02",
                    "title": f"Inspect Cold-Aisle Containment near Rack ({loc['row']}, {loc['col']})",
                    "category": "Airflow",
                    "priority": "High",
                    "impact_kw": 8.5,
                    "impact_pct": 4.2,
                    "rationale": "Localized thermal plume suggests recirculation or blocked perforated floor tile.",
                    "status": "Pending",
                }
            )
        else:
            recs.append(
                {
                    "id": "REC-01",
                    "title": f"Apply RF Optimal Setpoints: Chiller {target_chiller:.1f}%, AHU {target_ahu:.1f}%",
                    "category": "HVAC Energy",
                    "priority": "High",
                    "impact_kw": round(rf["current_power_kw"] - rf["optimized_power_kw"], 2),
                    "impact_pct": saving_pct,
                    "rationale": f"Maintains ASHRAE compliance (temp_dev <= {rf['dev_safety_limit']}°C) while cutting cooling power.",
                    "status": "Ready to Apply",
                }
            )

        if lstm["spike_detected"]:
            recs.append(
                {
                    "id": "REC-03",
                    "title": "Pre-stage AHU Fan Ramp Ahead of Predicted CPU Surge",
                    "category": "Workload-Aware Cooling",
                    "priority": "Medium",
                    "impact_kw": 5.4,
                    "impact_pct": 3.1,
                    "rationale": f"LSTM forecasts CPU rising to {lstm['predicted_peak_cpu_pct']:.1f}%. Pre-cooling prevents reactive chiller spikes.",
                    "status": "Ready to Apply",
                }
            )

        if cnn["predicted_class_index"] == 0:
            recs.append(
                {
                    "id": "REC-04",
                    "title": "Raise Supply Air Temperature by +1.5°C (Eliminate Overcooling)",
                    "category": "ASHRAE Envelope",
                    "priority": "High",
                    "impact_kw": round(rf["estimated_saving_kw"], 2),
                    "impact_pct": rf["estimated_saving_pct"],
                    "rationale": f"Mean room temp is {cnn['thermal_stats']['mean_temp_c']}°C (<22°C Optimal/Cold). Raising towards 23°C saves significant chiller energy.",
                    "status": "Ready to Apply",
                }
            )

        recs.append(
            {
                "id": "REC-05",
                "title": "Enable Dynamic Free-Cooling Economizer Mixing",
                "category": "Chiller Plant",
                "priority": "Low",
                "impact_kw": 6.8,
                "impact_pct": 4.5,
                "rationale": "Ambient temperature supports partial economizer operation during off-peak hours.",
                "status": "Scheduled",
            }
        )
        return recs

    def _fallback_explanation(self, cnn: Dict[str, Any], lstm: Dict[str, Any], rf: Dict[str, Any], decision: Dict[str, Any]) -> str:
        lines = [
            f"**Unified Decision ({decision['action_mode']}):** {decision['summary_headline']}.",
            f"- **CNN Thermal Assessment:** Classified as *{cnn['predicted_class']}* ({cnn['confidence']}% confidence), "
            f"mean temp {cnn['thermal_stats']['mean_temp_c']}°C, peak {cnn['thermal_stats']['max_temp_c']}°C.",
            f"- **LSTM Workload Forecast:** Current CPU {lstm['current_cpu_pct']}%, forecasted peak {lstm['predicted_peak_cpu_pct']}% ({lstm['trend']} trend).",
            f"- **Random Forest HVAC:** Current cooling {rf['current_power_kw']} kW; unconstrained RF optimum is {rf['optimized_power_kw']} kW "
            f"(Chiller {rf['recommended_chiller_pct']}%, AHU {rf['recommended_ahu_pct']}%).",
        ]
        if decision["conflicts"]:
            lines.append(
                f"- **Conflict Arbitration:** Detected {len(decision['conflicts'])} inter-agent conflict(s). "
                f"Prioritizing ASHRAE TC 9.9 thermal safety, target setpoints are Chiller **{decision['target_chiller_pct']}%** and AHU **{decision['target_ahu_pct']}%**."
            )
        else:
            lines.append(
                f"- **Consensus:** All 3 agents align safely. Applying Chiller **{decision['target_chiller_pct']}%** and AHU **{decision['target_ahu_pct']}%** "
                f"saves **{decision['expected_saving_pct']}%** cooling power."
            )
        return "\n".join(lines)

    async def _call_llm(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        if not self._has_live_llm():
            return None
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                if self.provider == "gemini":
                    url = (
                        f"https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{self.model}:generateContent?key={self.gemini_api_key}"
                    )
                    payload = {
                        "contents": [{"parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}]}],
                        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 600},
                    }
                    resp = await client.post(url, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    return data["candidates"][0]["content"]["parts"][0]["text"]
                else:
                    url = f"{self.openai_base_url}/chat/completions"
                    headers = {"Authorization": f"Bearer {self.openai_api_key}"}
                    payload = {
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.3,
                        "max_tokens": 600,
                    }
                    resp = await client.post(url, headers=headers, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    return data["choices"][0]["message"]["content"]
        except Exception:
            return None

    async def orchestrate(
        self,
        cnn: Dict[str, Any],
        lstm: Dict[str, Any],
        rf: Dict[str, Any],
        datacenter: Dict[str, Any],
    ) -> Dict[str, Any]:
        decision = self._detect_conflicts_and_arbitrate(cnn, lstm, rf, datacenter)

        system_prompt = (
            "You are the Central LLM Orchestrator for an AI-driven Data Center Energy & Thermal Management system. "
            "You synthesize outputs from a CNN thermal classifier, an LSTM CPU workload forecaster, and a Random Forest HVAC optimizer. "
            "Always prioritize ASHRAE TC 9.9 thermal safety over energy savings when conflicts exist. "
            "Respond concisely in 4-5 bullet points explaining the unified decision, any conflicts, and the cooling strategy."
        )
        user_prompt = json.dumps(
            {
                "cnn_summary": {
                    "class": cnn["predicted_class"],
                    "confidence": cnn["confidence"],
                    "thermal_stats": cnn["thermal_stats"],
                },
                "lstm_summary": {
                    "current_cpu_pct": lstm["current_cpu_pct"],
                    "predicted_peak_cpu_pct": lstm["predicted_peak_cpu_pct"],
                    "spike_detected": lstm["spike_detected"],
                    "trend": lstm["trend"],
                },
                "rf_summary": {
                    "current_power_kw": rf["current_power_kw"],
                    "optimized_power_kw": rf["optimized_power_kw"],
                    "recommended_chiller_pct": rf["recommended_chiller_pct"],
                    "recommended_ahu_pct": rf["recommended_ahu_pct"],
                    "estimated_saving_pct": rf["estimated_saving_pct"],
                },
                "arbitration": {
                    "action_mode": decision["action_mode"],
                    "safety_override_active": decision["safety_override_active"],
                    "conflicts": decision["conflicts"],
                    "target_chiller_pct": decision["target_chiller_pct"],
                    "target_ahu_pct": decision["target_ahu_pct"],
                },
            }
        )

        llm_text = await self._call_llm(system_prompt, user_prompt)
        if llm_text:
            decision["explanation"] = llm_text
            decision["llm_engine"] = f"Live LLM ({self.provider}:{self.model})"
        else:
            decision["explanation"] = self._fallback_explanation(cnn, lstm, rf, decision)
            decision["llm_engine"] = "Deterministic Reasoning Fallback (Configure API key in .env for live LLM)"

        return decision

    async def chat(
        self,
        message: str,
        history: List[Dict[str, str]],
        state_bundle: Dict[str, Any],
    ) -> Dict[str, Any]:
        cnn = state_bundle["cnn"]
        lstm = state_bundle["lstm"]
        rf = state_bundle["rf"]
        decision = state_bundle["orchestrator"]
        dc = state_bundle["datacenter"]

        context_snapshot = {
            "datacenter": dc,
            "cnn": {
                "predicted_class": cnn["predicted_class"],
                "confidence": cnn["confidence"],
                "thermal_stats": cnn["thermal_stats"],
            },
            "lstm": {
                "current_cpu_pct": lstm["current_cpu_pct"],
                "predicted_avg_cpu_pct": lstm["predicted_avg_cpu_pct"],
                "predicted_peak_cpu_pct": lstm["predicted_peak_cpu_pct"],
                "spike_detected": lstm["spike_detected"],
                "trend": lstm["trend"],
            },
            "random_forest": {
                "current_power_kw": rf["current_power_kw"],
                "optimized_power_kw": rf["optimized_power_kw"],
                "recommended_chiller_pct": rf["recommended_chiller_pct"],
                "recommended_ahu_pct": rf["recommended_ahu_pct"],
                "estimated_saving_pct": rf["estimated_saving_pct"],
                "current_temp_dev": rf["current_temp_dev"],
                "dev_safety_limit": rf["dev_safety_limit"],
            },
            "orchestrator_decision": {
                "action_mode": decision["action_mode"],
                "summary_headline": decision["summary_headline"],
                "safety_override_active": decision["safety_override_active"],
                "target_chiller_pct": decision["target_chiller_pct"],
                "target_ahu_pct": decision["target_ahu_pct"],
                "expected_saving_pct": decision["expected_saving_pct"],
                "conflicts": decision["conflicts"],
                "alerts": decision["alerts"],
            },
        }

        system_prompt = (
            "You are the AI Data Center Assistant connected to the Central LLM Orchestrator. "
            "Use ONLY the live telemetry and agent outputs provided below to answer the user's question clearly, accurately, and concisely.\n"
            f"LIVE CONTEXT:\n{json.dumps(context_snapshot, indent=2)}"
        )

        recent_history = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-6:])
        full_user_prompt = f"{recent_history}\nUSER: {message}" if recent_history else message

        llm_reply = await self._call_llm(system_prompt, full_user_prompt)
        if llm_reply:
            return {
                "reply": llm_reply,
                "engine": f"Live LLM ({self.provider}:{self.model})",
                "context_used": ["CNN", "LSTM", "Random Forest", "Orchestrator", "Datacenter Metrics"],
            }

        # Context-aware fallback chatbot
        q = message.lower()
        if any(k in q for k in ("conflict", "disagree", "override", "safety")):
            if decision["conflicts"]:
                c_txt = "\n".join(f"- **{c['id']}** ({c['severity']}): {c['description']} *Resolution:* {c['resolution']}" for c in decision["conflicts"])
                reply = f"There are **{len(decision['conflicts'])} active conflict(s)** detected by the orchestrator:\n{c_txt}\n\nSafety override is **{'ACTIVE' if decision['safety_override_active'] else 'inactive'}**."
            else:
                reply = f"No conflicts are currently detected. All three agents agree on **{decision['action_mode']}**, targeting Chiller **{decision['target_chiller_pct']}%** and AHU **{decision['target_ahu_pct']}%**."
        elif any(k in q for k in ("cnn", "thermal", "temp", "heat", "hotspot", "ashrae")):
            loc = cnn["thermal_stats"]["hotspot_location"]
            reply = (
                f"**CNN Thermal Monitor** classifies the data center as **{cnn['predicted_class']}** with **{cnn['confidence']}%** confidence.\n"
                f"- Mean temperature: **{cnn['thermal_stats']['mean_temp_c']}°C** | Peak: **{cnn['thermal_stats']['max_temp_c']}°C** at rack grid `({loc['row']}, {loc['col']})`\n"
                f"- Mean relative humidity: **{cnn['thermal_stats']['mean_humidity_pct']}%**\n"
                f"- Hotspot cells (>=27°C): **{cnn['thermal_stats']['hotspot_cells_count']}**"
            )
        elif any(k in q for k in ("lstm", "cpu", "workload", "forecast", "predict", "spike")):
            reply = (
                f"**LSTM Workload Forecaster** reports current CPU utilization at **{lstm['current_cpu_pct']}%**.\n"
                f"- Forecasted average: **{lstm['predicted_avg_cpu_pct']}%** | Forecasted peak: **{lstm['predicted_peak_cpu_pct']}%**\n"
                f"- Trend: **{lstm['trend']}** | Spike alert: **{'YES' if lstm['spike_detected'] else 'No'}**\n"
                f"- Test RMSE (normalized): `{lstm['rmse_norm']}`"
            )
        elif any(k in q for k in ("rf", "random forest", "hvac", "chiller", "ahu", "cooling", "energy", "saving", "strategy")):
            reply = (
                f"**Cooling Strategy & Random Forest HVAC Optimizer:**\n"
                f"- Current cooling power: **{rf['current_power_kw']} kW** (Chiller {rf['current_chiller_pct']}%, AHU {rf['current_ahu_pct']}%)\n"
                f"- RF unconstrained optimum: **{rf['optimized_power_kw']} kW** (saves **{rf['estimated_saving_pct']}%**)\n"
                f"- **Orchestrator Final Setpoints:** Chiller **{decision['target_chiller_pct']}%**, AHU **{decision['target_ahu_pct']}%** "
                f"(Mode: `{decision['action_mode']}`, expected cooling power **{decision['expected_cooling_power_kw']} kW**)."
            )
        elif any(k in q for k in ("alert", "status", "health", "pue", "state", "summary")):
            alerts_txt = (
                "\n".join(f"- [{a['severity'].upper()}] {a['source']}: {a['message']}" for a in decision["alerts"])
                if decision["alerts"]
                else "- No active critical alerts."
            )
            reply = (
                f"**Current Data Center State (Scenario: {dc['scenario']}):**\n"
                f"- PUE: **{dc['pue']}** | Total Power: **{dc['total_power_kw']} kW** | Cooling Power: **{dc['cooling_power_kw']} kW**\n"
                f"- Thermal Class: **{cnn['predicted_class']}** | CPU Load: **{lstm['current_cpu_pct']}%**\n"
                f"- Orchestrator Mode: **{decision['action_mode']}**\n\n**Active Alerts:**\n{alerts_txt}"
            )
        else:
            reply = (
                f"{decision['explanation']}\n\n"
                f"*Tip: Ask me about the CNN thermal map, LSTM CPU forecast, Random Forest HVAC savings, active conflicts, or current alerts.*"
            )

        return {
            "reply": reply,
            "engine": "Deterministic Reasoning Fallback (Configure API key in .env for live LLM)",
            "context_used": ["CNN", "LSTM", "Random Forest", "Orchestrator", "Datacenter Metrics"],
        }
