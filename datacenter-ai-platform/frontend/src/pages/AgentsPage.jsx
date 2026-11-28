import React from 'react';
import { Bot, Thermometer, Cpu, Wind, RefreshCw, ArrowRight } from 'lucide-react';
import { Card, SeverityBadge, ProvenanceBadge } from '../components/SharedUI';

export default function AgentsPage({ data, onRefresh, loading, onNavigate }) {
  if (!data) return null;
  const { cnn, lstm, rf } = data;

  const agents = [
    {
      id: 'cnn',
      name: 'CNN Thermal Monitor',
      branch: 'cnn-datacenter-energy',
      file: 'Datacenter_Energy_Efficiency/cnn_model_improved.py',
      icon: Thermometer,
      color: 'text-cyan-400',
      page: 'thermal',
      severity: cnn.severity,
      inputDesc: '2×16×16 Spatial Thermal & Humidity Grid',
      outputDesc: `${cnn.predicted_class} (${cnn.confidence}% conf.)`,
      provenance: cnn.data_provenance,
      metrics: [
        { k: 'Mean Temp', v: `${cnn.thermal_stats.mean_temp_c}°C` },
        { k: 'Peak Temp', v: `${cnn.thermal_stats.max_temp_c}°C` },
        { k: 'Hotspot Cells', v: cnn.thermal_stats.hotspot_cells_count },
      ],
    },
    {
      id: 'lstm',
      name: 'LSTM Workload Forecaster',
      branch: 'main / random-forest-hvac',
      file: 'lstm/lstm_model.py',
      icon: Cpu,
      color: 'text-violet-400',
      page: 'workload',
      severity: lstm.severity,
      inputDesc: '30-step Sliding Window (CPU % & Memory %)',
      outputDesc: `Peak ${lstm.predicted_peak_cpu_pct}% (${lstm.trend})`,
      provenance: lstm.data_provenance,
      metrics: [
        { k: 'Current CPU', v: `${lstm.current_cpu_pct}%` },
        { k: 'Forecast Avg', v: `${lstm.predicted_avg_cpu_pct}%` },
        { k: 'Spike Alert', v: lstm.spike_detected ? 'YES' : 'No' },
      ],
    },
    {
      id: 'rf',
      name: 'Random Forest HVAC Optimizer',
      branch: 'random-forest-hvac',
      file: 'notebookba711cdf6b.ipynb',
      icon: Wind,
      color: 'text-emerald-400',
      page: 'hvac',
      severity: rf.severity,
      inputDesc: '9 Telemetry Features (Workload, Temps, Chiller, AHU, Time)',
      outputDesc: `Chiller ${rf.recommended_chiller_pct}% / AHU ${rf.recommended_ahu_pct}%`,
      provenance: rf.data_provenance,
      metrics: [
        { k: 'Current Power', v: `${rf.current_power_kw} kW` },
        { k: 'Optimized Power', v: `${rf.optimized_power_kw} kW` },
        { k: 'Est. Saving', v: `${rf.estimated_saving_pct}%` },
      ],
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2">
            <Bot className="w-5 h-5 text-cyan-400" /> Connected AI Agents
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            All 3 existing models integrated via read-only adapters into the Central LLM Orchestrator.
          </p>
        </div>
        <button
          onClick={onRefresh}
          disabled={loading}
          className="px-4 py-2 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-xs flex items-center gap-2 transition-colors disabled:opacity-50"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} /> Run All 3 Agents
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {agents.map((ag) => {
          const Icon = ag.icon;
          return (
            <Card key={ag.id} className="flex flex-col justify-between">
              <div className="space-y-4">
                <div className="flex items-start justify-between">
                  <div className="flex items-center gap-3">
                    <div className="p-2.5 rounded-xl bg-slate-900 border border-slate-800">
                      <Icon className={`w-5 h-5 ${ag.color}`} />
                    </div>
                    <div>
                      <h3 className="font-semibold text-white text-sm">{ag.name}</h3>
                      <p className="text-[11px] font-mono text-slate-400">branch: {ag.branch}</p>
                    </div>
                  </div>
                  <SeverityBadge severity={ag.severity} />
                </div>

                <div className="text-xs space-y-2 bg-slate-900/70 p-3.5 rounded-xl border border-slate-800/80">
                  <div>
                    <ProvenanceBadge provenance={ag.provenance} />
                  </div>
                  <div>
                    <span className="text-slate-400">Source: </span>
                    <span className="font-mono text-slate-200">{ag.file}</span>
                  </div>
                  <div>
                    <span className="text-slate-400">Input: </span>
                    <span className="text-slate-200">{ag.inputDesc}</span>
                  </div>
                  <div>
                    <span className="text-slate-400">Live Verdict: </span>
                    <span className="text-cyan-300 font-semibold">{ag.outputDesc}</span>
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-2 text-center">
                  {ag.metrics.map((m) => (
                    <div key={m.k} className="p-2.5 rounded-lg bg-slate-950/80 border border-slate-800/80">
                      <p className="text-[10px] text-slate-400">{m.k}</p>
                      <p className="text-xs font-bold font-mono text-white mt-0.5">{m.v}</p>
                    </div>
                  ))}
                </div>
              </div>

              <button
                onClick={() => onNavigate(ag.page)}
                className="mt-5 w-full py-2.5 rounded-xl bg-slate-800/80 hover:bg-slate-800 text-xs font-semibold text-slate-200 flex items-center justify-center gap-1.5 transition-colors"
              >
                Open Dedicated View <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </Card>
          );
        })}
      </div>
    </div>
  );
}
