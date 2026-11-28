import React from 'react';
import {
  Zap,
  Thermometer,
  Cpu,
  ShieldCheck,
  AlertTriangle,
  ArrowRight,
  Sparkles,
  BrainCircuit,
} from 'lucide-react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import { Card, StatCard, SeverityBadge } from '../components/SharedUI';

export default function DashboardPage({ data, onNavigate }) {
  if (!data) return null;
  const { datacenter, cnn, lstm, rf, orchestrator } = data;

  return (
    <div className="space-y-6">
      {/* LLM Unified Decision Banner */}
      <div
        className={`rounded-2xl p-5 border ${
          orchestrator.safety_override_active
            ? 'bg-gradient-to-r from-rose-950/60 via-[#0d1426] to-amber-950/30 border-rose-500/40'
            : 'bg-gradient-to-r from-cyan-950/50 via-[#0d1426] to-emerald-950/30 border-cyan-500/30'
        }`}
      >
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex items-center gap-2.5">
              <BrainCircuit className="w-5 h-5 text-cyan-400" />
              <span className="text-xs font-bold uppercase tracking-wider text-cyan-400">
                Central LLM Orchestrator Decision
              </span>
              <SeverityBadge severity={orchestrator.priority_level} />
              {orchestrator.safety_override_active && (
                <span className="px-2.5 py-0.5 text-[11px] font-bold rounded-full bg-rose-500/20 text-rose-300 border border-rose-500/40">
                  SAFETY OVERRIDE ACTIVE
                </span>
              )}
            </div>
            <h2 className="text-xl font-bold text-white">{orchestrator.summary_headline}</h2>
            <p className="text-xs text-slate-400">
              Engine: <span className="text-slate-300 font-mono">{orchestrator.llm_engine}</span>
            </p>
          </div>
          <div className="flex items-center gap-3 shrink-0">
            <div className="px-4 py-2.5 rounded-xl bg-slate-900/90 border border-slate-800 text-center">
              <p className="text-[11px] text-slate-400">Target Chiller</p>
              <p className="text-lg font-bold font-mono text-cyan-300">{orchestrator.target_chiller_pct}%</p>
            </div>
            <div className="px-4 py-2.5 rounded-xl bg-slate-900/90 border border-slate-800 text-center">
              <p className="text-[11px] text-slate-400">Target AHU</p>
              <p className="text-lg font-bold font-mono text-cyan-300">{orchestrator.target_ahu_pct}%</p>
            </div>
            <button
              onClick={() => onNavigate('recommendations')}
              className="px-4 py-3 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-sm flex items-center gap-1.5 transition-colors"
            >
              View Plan <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard
          title="Power Usage Effectiveness"
          value={datacenter.pue}
          subtitle={`Total: ${datacenter.total_power_kw} kW | IT: ${datacenter.it_power_kw} kW`}
          icon={Zap}
          accent="cyan"
          badge={<span className="text-emerald-400 font-medium">Optimal Target &lt; 1.45</span>}
        />
        <StatCard
          title="Peak Rack Temp (CNN)"
          value={`${cnn.thermal_stats.max_temp_c}°C`}
          subtitle={`Mean: ${cnn.thermal_stats.mean_temp_c}°C | ${cnn.predicted_class}`}
          icon={Thermometer}
          accent={cnn.predicted_class_index >= 2 ? 'rose' : 'emerald'}
          badge={<span className="text-slate-300">Confidence: <strong className="font-mono">{cnn.confidence}%</strong></span>}
        />
        <StatCard
          title="CPU Workload (LSTM)"
          value={`${lstm.current_cpu_pct}%`}
          subtitle={`Forecast Peak: ${lstm.predicted_peak_cpu_pct}% (${lstm.trend})`}
          icon={Cpu}
          accent={lstm.spike_detected ? 'amber' : 'violet'}
          badge={
            lstm.spike_detected ? (
              <span className="text-amber-300 font-medium">Workload Spike Forecasted</span>
            ) : (
              <span className="text-emerald-400 font-medium">Within Nominal Envelope</span>
            )
          }
        />
        <StatCard
          title="HVAC Savings (RF)"
          value={`${orchestrator.expected_saving_pct}%`}
          subtitle={`Current: ${rf.current_power_kw} kW → Target: ${orchestrator.expected_cooling_power_kw} kW`}
          icon={Sparkles}
          accent="emerald"
          badge={<span className="text-slate-300">RF Potential: <strong className="font-mono">{rf.estimated_saving_pct}%</strong></span>}
        />
      </div>

      {/* Charts + Conflict Summary */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <Card className="xl:col-span-2">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-base font-semibold text-white">LSTM CPU Workload & Forecast Horizon</h3>
              <p className="text-xs text-slate-400">Historical/demo CPU trace + 12-step future prediction</p>
            </div>
            <button
              onClick={() => onNavigate('workload')}
              className="text-xs text-cyan-400 hover:text-cyan-300 font-medium"
            >
              Open LSTM View →
            </button>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={lstm.timeline}>
                <defs>
                  <linearGradient id="cpuGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#06b6d4" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#06b6d4" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="fcGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#f59e0b" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#f59e0b" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="step" stroke="#64748b" tick={{ fontSize: 11 }} interval={8} />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} domain={[0, 100]} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '12px' }}
                />
                <Area type="monotone" dataKey="actual_cpu" name="Actual CPU %" stroke="#06b6d4" fill="url(#cpuGrad)" strokeWidth={2} />
                <Area type="monotone" dataKey="forecast_cpu" name="LSTM Forecast %" stroke="#f59e0b" fill="url(#fcGrad)" strokeWidth={2} strokeDasharray="4 4" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-base font-semibold text-white">Inter-Agent Conflicts & Alerts</h3>
            <ShieldCheck className="w-5 h-5 text-cyan-400" />
          </div>
          <div className="space-y-3">
            {orchestrator.conflicts.length === 0 ? (
              <div className="p-4 rounded-xl bg-emerald-500/10 border border-emerald-500/25 text-xs text-emerald-300">
                All 3 AI agents are aligned. No thermal or workload conflicts detected.
              </div>
            ) : (
              orchestrator.conflicts.map((c) => (
                <div key={c.id} className="p-3.5 rounded-xl bg-amber-500/10 border border-amber-500/30 space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold text-amber-300 flex items-center gap-1.5">
                      <AlertTriangle className="w-3.5 h-3.5" /> {c.id}
                    </span>
                    <SeverityBadge severity={c.severity} />
                  </div>
                  <p className="text-xs text-slate-300 leading-relaxed">{c.description}</p>
                  <p className="text-[11px] text-cyan-300 font-medium">Resolution: {c.resolution}</p>
                </div>
              ))
            )}

            <div className="pt-2 border-t border-slate-800">
              <p className="text-xs font-semibold text-slate-300 mb-2">LLM Natural Language Summary</p>
              <p className="text-xs text-slate-400 whitespace-pre-line leading-relaxed">
                {orchestrator.explanation}
              </p>
            </div>
          </div>
        </Card>
      </div>

      {/* 3-Agent Quick Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <Card className="cursor-pointer hover:border-cyan-500/40 transition-all" >
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-bold uppercase text-cyan-400">Agent 1 • CNN</span>
            <SeverityBadge severity={cnn.severity} />
          </div>
          <h4 className="font-semibold text-white">{cnn.predicted_class}</h4>
          <p className="text-xs text-slate-400 mt-1">
            Hotspot at rack ({cnn.thermal_stats.hotspot_location.row}, {cnn.thermal_stats.hotspot_location.col}) • {cnn.thermal_stats.hotspot_cells_count} cells ≥27°C
          </p>
          <button onClick={() => onNavigate('thermal')} className="mt-3 text-xs text-cyan-400 hover:underline">
            Inspect 16×16 Thermal Map →
          </button>
        </Card>

        <Card className="cursor-pointer hover:border-violet-500/40 transition-all">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-bold uppercase text-violet-400">Agent 2 • LSTM</span>
            <SeverityBadge severity={lstm.severity} />
          </div>
          <h4 className="font-semibold text-white">Peak Forecast: {lstm.predicted_peak_cpu_pct}% CPU</h4>
          <p className="text-xs text-slate-400 mt-1">
            Current: {lstm.current_cpu_pct}% • Delta: {lstm.cpu_delta_pct >= 0 ? `+${lstm.cpu_delta_pct}` : lstm.cpu_delta_pct}%
          </p>
          <button onClick={() => onNavigate('workload')} className="mt-3 text-xs text-violet-400 hover:underline">
            Inspect Workload Forecast →
          </button>
        </Card>

        <Card className="cursor-pointer hover:border-emerald-500/40 transition-all">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-bold uppercase text-emerald-400">Agent 3 • Random Forest</span>
            <SeverityBadge severity={rf.severity} />
          </div>
          <h4 className="font-semibold text-white">Optimal Cooling: {rf.optimized_power_kw} kW</h4>
          <p className="text-xs text-slate-400 mt-1">
            Chiller {rf.recommended_chiller_pct}% • AHU {rf.recommended_ahu_pct}% ({rf.estimated_saving_pct}% saved)
          </p>
          <button onClick={() => onNavigate('hvac')} className="mt-3 text-xs text-emerald-400 hover:underline">
            Open HVAC Optimizer →
          </button>
        </Card>
      </div>
    </div>
  );
}
