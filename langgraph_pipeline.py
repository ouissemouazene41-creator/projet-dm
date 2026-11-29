"""
LangGraph Pipeline — Datacenter Energy Efficiency
---------------------------------------------------
Flow:
 [LSTM 1 (Jobs)]   ──┐
 [LSTM 2 (Alibaba)] ──┼──▶ [Random Forest] ──▶ AC Temperature Decision
 [CNN (Heatmap)]   ──┘

Each model runs as its own LangGraph node and writes its output to a shared State.
The Random Forest reads all three outputs and decides the optimal AC setpoint (°C).
"""

import numpy as np
from typing import TypedDict
from langgraph.graph import StateGraph, END


# ── SHARED STATE ───────────────────────────────────────────────
# All nodes read from and write to this shared dictionary.
class PipelineState(TypedDict):
    pred_cpu_jobs: float        # LSTM 1 output: predicted CPU % from jobs data
    pred_cpu_alibaba: float     # LSTM 2 output: predicted CPU % from server telemetry
    hotspot_score: float        # CNN output: 0.0 (cool) to 1.0 (critical hotspot)
    ac_setpoint: float          # Random Forest output: recommended AC temp in °C
    energy_saved_pct: float     # Estimated % energy saved vs fixed 18°C baseline


# ── NODE 1: LSTM 1 — Jobs Dataset ─────────────────────────────
def lstm1_node(state: PipelineState) -> dict:
    """
    Predict CPU usage from incoming job metadata (Requested_CPUs, Used_CPUs, etc.)
    In production: load saved lstm_job model and run model.predict(latest_window).
    Here: simulated with realistic random values.
    """
    pred_cpu_jobs = float(np.clip(np.random.normal(loc=0.65, scale=0.12), 0.0, 1.0))
    print(f"[LSTM 1 - Jobs]    Predicted CPU (normalized): {pred_cpu_jobs:.4f}")
    return {"pred_cpu_jobs": pred_cpu_jobs}


# ── NODE 2: LSTM 2 — Alibaba Cluster Trace ────────────────────
def lstm2_node(state: PipelineState) -> dict:
    """
    Predict CPU usage from last 10 timesteps of server telemetry (cpu_util_percent, etc.)
    In production: load saved lstm_2 model and run model.predict(latest_window).
    Here: simulated with realistic random values.
    """
    pred_cpu_alibaba = float(np.clip(np.random.normal(loc=0.70, scale=0.10), 0.0, 1.0))
    print(f"[LSTM 2 - Alibaba] Predicted CPU (normalized): {pred_cpu_alibaba:.4f}")
    return {"pred_cpu_alibaba": pred_cpu_alibaba}


# ── NODE 3: CNN — 2D Rack Thermal Heatmap ─────────────────────
def cnn_node(state: PipelineState) -> dict:
    """
    Analyze 8x8 rack temperature grid and return a hotspot score (0.0 to 1.0).
    In production: load saved CNN model and run model.predict(thermal_grid).
    Here: simulated with a random temperature grid.
    """
    grid_size = 8
    base_temp = 22.0 + state["pred_cpu_alibaba"] * 12.0
    thermal_grid = np.random.normal(base_temp, 1.5, (grid_size, grid_size))

    # Randomly add a hotspot 40% of the time
    if np.random.rand() > 0.6:
        thermal_grid[3:5, 4:6] += np.random.uniform(5.0, 10.0)

    max_temp = float(np.max(thermal_grid))
    # Normalize to 0-1 scale (25°C = cool, 40°C+ = critical)
    hotspot_score = float(np.clip((max_temp - 25.0) / 15.0, 0.0, 1.0))
    print(f"[CNN - Heatmap]    Max rack temp: {max_temp:.1f}°C | Hotspot score: {hotspot_score:.4f}")
    return {"hotspot_score": hotspot_score}


# ── NODE 4: RANDOM FOREST — AC Decision ───────────────────────
def random_forest_node(state: PipelineState) -> dict:
    """
    Combine LSTM 1, LSTM 2, and CNN outputs to decide the optimal AC temperature.
    In production: load trained RandomForestRegressor and run .predict([[...]])
    Here: rule-based simulation matching what a trained RF would learn.

    Features used:
     - pred_cpu_jobs:    upcoming job pressure (proactive signal)
     - pred_cpu_alibaba: current live CPU trend (reactive signal)
     - hotspot_score:    severity of rack overheating (spatial signal)
    """
    cpu_jobs    = state["pred_cpu_jobs"]
    cpu_alibaba = state["pred_cpu_alibaba"]
    hotspot     = state["hotspot_score"]

    # Weighted CPU signal: LSTM 2 (live) weighted slightly higher
    combined_cpu = (0.4 * cpu_jobs) + (0.6 * cpu_alibaba)

    # RF learned rule: raise AC temp when load is low to save energy,
    # lower it aggressively when hotspots are detected.
    baseline_setpoint = 24.5
    ac_setpoint = baseline_setpoint - (combined_cpu * 8.0) - (hotspot * 6.0)
    ac_setpoint = float(np.clip(ac_setpoint, 16.0, 26.0))

    # Energy savings vs fixed 18°C baseline (industry rule: ~4.5% per °C raised)
    energy_saved_pct = max(0.0, (ac_setpoint - 18.0) * 4.5)

    print(f"\n[Random Forest]    Decision Summary:")
    print(f"  LSTM 1 CPU prediction : {cpu_jobs:.4f}")
    print(f"  LSTM 2 CPU prediction : {cpu_alibaba:.4f}")
    print(f"  CNN Hotspot score     : {hotspot:.4f}")
    print(f"  ➡  AC Setpoint        : {ac_setpoint:.1f}°C")
    print(f"  ⚡ Energy saved vs 18°C baseline: {energy_saved_pct:.1f}%")

    return {"ac_setpoint": ac_setpoint, "energy_saved_pct": energy_saved_pct}


# ── BUILD LANGGRAPH ────────────────────────────────────────────
def build_pipeline() -> StateGraph:
    graph = StateGraph(PipelineState)

    # Register nodes
    graph.add_node("lstm1",         lstm1_node)
    graph.add_node("lstm2",         lstm2_node)
    graph.add_node("cnn",           cnn_node)
    graph.add_node("random_forest", random_forest_node)

    # LSTM 1 and LSTM 2 run first (parallel-like in LangGraph via fan-out)
    graph.set_entry_point("lstm1")
    graph.add_edge("lstm1", "lstm2")
    graph.add_edge("lstm2", "cnn")

    # After CNN, all 3 outputs are in state → feed Random Forest
    graph.add_edge("cnn", "random_forest")
    graph.add_edge("random_forest", END)

    return graph.compile()


# ── RUN ───────────────────────────────────────────────────────
if __name__ == "__main__":
    pipeline = build_pipeline()

    initial_state: PipelineState = {
        "pred_cpu_jobs":    0.0,
        "pred_cpu_alibaba": 0.0,
        "hotspot_score":    0.0,
        "ac_setpoint":      18.0,
        "energy_saved_pct": 0.0,
    }

    print("=" * 55)
    print("  Datacenter Energy Efficiency — LangGraph Pipeline")
    print("=" * 55)
    result = pipeline.invoke(initial_state)
    print("=" * 55)
    print(f"\n✅ Final AC Setpoint : {result['ac_setpoint']:.1f}°C")
    print(f"✅ Energy Saved      : {result['energy_saved_pct']:.1f}% vs fixed 18°C baseline")
