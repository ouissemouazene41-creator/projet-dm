"""
FastAPI Backend for the AI Data Center Energy & Thermal Management Platform.
Connects the 3 existing agents (CNN, LSTM, Random Forest) via adapters and
routes all decisions through the Central LLM Orchestrator.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv()

from adapters.cnn_adapter import CNNThermalAdapter  # noqa: E402
from adapters.lstm_adapter import LSTMWorkloadAdapter  # noqa: E402
from adapters.rf_adapter import RandomForestHVACAdapter  # noqa: E402
from orchestrator.llm_orchestrator import CentralLLMOrchestrator  # noqa: E402

app = FastAPI(
    title="DataCenter AI Orchestrator API",
    version="1.0.0",
    description="Multi-Agent AI Platform integrating CNN, LSTM, Random Forest, and Central LLM Orchestrator",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize existing agent adapters once on startup
cnn_agent = CNNThermalAdapter()
lstm_agent = LSTMWorkloadAdapter()
rf_agent = RandomForestHVACAdapter()
orchestrator = CentralLLMOrchestrator()

# Active simulation state
ACTIVE_STATE: Dict[str, Any] = {
    "scenario": "nominal",
    "sample_index": 0,
    "temp_offset": 0.0,
    "ambient_temp": 20.5,
    "chiller_pct": 66.0,
    "ahu_pct": 70.0,
}

SCENARIO_PRESETS: Dict[str, Dict[str, Any]] = {
    "optimal": {"sample_index": 0, "temp_offset": 0.0, "ambient_temp": 16.0, "chiller_pct": 74.0, "ahu_pct": 76.0},
    "nominal": {"sample_index": 0, "temp_offset": 0.0, "ambient_temp": 20.5, "chiller_pct": 66.0, "ahu_pct": 70.0},
    "hotspot": {"sample_index": 2, "temp_offset": 0.0, "ambient_temp": 24.0, "chiller_pct": 58.0, "ahu_pct": 60.0},
    "high_load": {"sample_index": 1, "temp_offset": 1.2, "ambient_temp": 23.0, "chiller_pct": 62.0, "ahu_pct": 65.0},
    "critical": {"sample_index": 0, "temp_offset": 0.0, "ambient_temp": 29.0, "chiller_pct": 52.0, "ahu_pct": 55.0},
    "overcooling": {"sample_index": 1, "temp_offset": -0.5, "ambient_temp": 15.0, "chiller_pct": 82.0, "ahu_pct": 84.0},
}


class SimulateRequest(BaseModel):
    scenario: str = "nominal"
    sample_index: Optional[int] = None
    temp_offset: Optional[float] = None
    chiller_pct: Optional[float] = None
    ahu_pct: Optional[float] = None
    ambient_temp: Optional[float] = None


class ChatRequest(BaseModel):
    message: str
    history: List[Dict[str, str]] = []


async def compute_full_state() -> Dict[str, Any]:
    scenario = ACTIVE_STATE["scenario"]
    cnn_out = cnn_agent.predict_sample(
        scenario=scenario,
        sample_index=ACTIVE_STATE["sample_index"],
        temp_offset=ACTIVE_STATE["temp_offset"],
    )
    lstm_out = lstm_agent.predict_forecast(scenario=scenario, horizon=12)

    inlet_temp = cnn_out["thermal_stats"]["mean_temp_c"]
    outlet_temp = round(inlet_temp + 5.8 + (lstm_out["current_cpu_pct"] / 25.0), 2)

    rf_out = rf_agent.optimize_hvac(
        workload=lstm_out["current_cpu_pct"],
        inlet_temp=inlet_temp,
        outlet_temp=outlet_temp,
        ambient_temp=ACTIVE_STATE["ambient_temp"],
        current_chiller=ACTIVE_STATE["chiller_pct"],
        current_ahu=ACTIVE_STATE["ahu_pct"],
    )

    it_power_kw = round(140.0 + lstm_out["current_cpu_pct"] * 2.4, 2)
    cooling_kw = rf_out["current_power_kw"]
    total_kw = round(it_power_kw + cooling_kw + 18.5, 2)
    pue = round(total_kw / it_power_kw, 3)

    datacenter = {
        "scenario": scenario,
        "pue": pue,
        "it_power_kw": it_power_kw,
        "cooling_power_kw": cooling_kw,
        "total_power_kw": total_kw,
        "inlet_temp_c": inlet_temp,
        "outlet_temp_c": outlet_temp,
        "ambient_temp_c": ACTIVE_STATE["ambient_temp"],
        "peak_rack_temp_c": cnn_out["thermal_stats"]["max_temp_c"],
        "mean_humidity_pct": cnn_out["thermal_stats"]["mean_humidity_pct"],
        "active_racks": 64,
        "sensors_online": 256,
        "chiller_pct": ACTIVE_STATE["chiller_pct"],
        "ahu_pct": ACTIVE_STATE["ahu_pct"],
    }

    orch_out = await orchestrator.orchestrate(cnn_out, lstm_out, rf_out, datacenter)

    return {
        "datacenter": datacenter,
        "cnn": cnn_out,
        "lstm": lstm_out,
        "rf": rf_out,
        "orchestrator": orch_out,
    }


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "agents_loaded": ["CNN Thermal Monitor", "LSTM Workload Forecaster", "Random Forest HVAC Optimizer"],
        "models_status": {
            "cnn": {"status": "loaded", "original_weights": True, "original_dataset": True},
            "lstm": {"status": "loaded", "original_weights": False, "original_dataset": lstm_agent.is_original_dataset},
            "random_forest": {"status": "loaded", "original_weights": False, "original_dataset": rf_agent.is_original_dataset},
        },
        "llm_live": orchestrator._has_live_llm(),
    }


@app.get("/api/dashboard")
async def get_dashboard() -> Dict[str, Any]:
    return await compute_full_state()


@app.post("/api/scenarios/simulate")
async def simulate_scenario(req: SimulateRequest) -> Dict[str, Any]:
    preset = SCENARIO_PRESETS.get(req.scenario, SCENARIO_PRESETS["nominal"])
    ACTIVE_STATE["scenario"] = req.scenario
    ACTIVE_STATE["sample_index"] = req.sample_index if req.sample_index is not None else preset["sample_index"]
    ACTIVE_STATE["temp_offset"] = req.temp_offset if req.temp_offset is not None else preset["temp_offset"]
    ACTIVE_STATE["ambient_temp"] = req.ambient_temp if req.ambient_temp is not None else preset["ambient_temp"]
    ACTIVE_STATE["chiller_pct"] = req.chiller_pct if req.chiller_pct is not None else preset["chiller_pct"]
    ACTIVE_STATE["ahu_pct"] = req.ahu_pct if req.ahu_pct is not None else preset["ahu_pct"]
    return await compute_full_state()


@app.get("/api/agents/cnn")
def get_cnn_only(scenario: Optional[str] = None, sample_index: Optional[int] = None) -> Dict[str, Any]:
    return cnn_agent.predict_sample(
        scenario=scenario or ACTIVE_STATE["scenario"],
        sample_index=sample_index if sample_index is not None else ACTIVE_STATE["sample_index"],
        temp_offset=ACTIVE_STATE["temp_offset"],
    )


@app.get("/api/agents/lstm")
def get_lstm_only(scenario: Optional[str] = None, horizon: int = 12) -> Dict[str, Any]:
    return lstm_agent.predict_forecast(scenario=scenario or ACTIVE_STATE["scenario"], horizon=horizon)


@app.get("/api/agents/random-forest")
def get_rf_only(chiller: Optional[float] = None, ahu: Optional[float] = None) -> Dict[str, Any]:
    ch = chiller if chiller is not None else ACTIVE_STATE["chiller_pct"]
    ah = ahu if ahu is not None else ACTIVE_STATE["ahu_pct"]
    cnn_out = cnn_agent.predict_sample(scenario=ACTIVE_STATE["scenario"], sample_index=ACTIVE_STATE["sample_index"])
    lstm_out = lstm_agent.predict_forecast(scenario=ACTIVE_STATE["scenario"])
    inlet = cnn_out["thermal_stats"]["mean_temp_c"]
    return rf_agent.optimize_hvac(
        workload=lstm_out["current_cpu_pct"],
        inlet_temp=inlet,
        outlet_temp=round(inlet + 6.0, 2),
        ambient_temp=ACTIVE_STATE["ambient_temp"],
        current_chiller=ch,
        current_ahu=ah,
    )


@app.get("/api/models/info")
def get_models_info() -> Dict[str, Any]:
    return {
        "cnn": cnn_agent.get_model_info(),
        "lstm": lstm_agent.get_model_info(),
        "random_forest": rf_agent.get_model_info(),
        "orchestrator": {
            "name": "Central LLM Orchestrator",
            "provider": orchestrator.provider,
            "model": orchestrator.model,
            "live_api_configured": orchestrator._has_live_llm(),
            "fallback_enabled": True,
        },
    }


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest) -> Dict[str, Any]:
    state = await compute_full_state()
    return await orchestrator.chat(req.message, req.history, state)
