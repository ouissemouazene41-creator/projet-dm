import React from 'react';
import { Server, Activity, AlertCircle, Sliders } from 'lucide-react';
import { Card, StatCard, SeverityBadge, ThermalHeatmapGrid } from '../components/SharedUI';

const SCENARIOS = [
  { id: 'optimal', label: 'Optimal / Cold (<22°C)', desc: 'Overcooled room with high energy saving opportunity' },
  { id: 'nominal', label: 'Nominal ASHRAE (22-27°C)', desc: 'Balanced production load within ASHRAE envelope' },
  { id: 'hotspot', label: 'Localized Hotspot (27-32°C)', desc: 'Triggers thermal-vs-energy conflict arbitration' },
  { id: 'high_load', label: 'High CPU Surge', desc: 'LSTM forecasts imminent workload spike' },
  { id: 'critical', label: 'Critical Overheat (>32°C)', desc: 'Emergency cooling safety override' },
];

export default function MonitoringPage({ data, onSimulate, loading }) {
  if (!data) return null;
  const { datacenter, cnn, orchestrator } = data;

  return (
    <div className="space-y-6">
      <Card>
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-4">
          <div>
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <Sliders className="w-4 h-4 text-cyan-400" /> Historical & Demo Scenario Simulator
            </h3>
            <p className="text-xs text-slate-400">
              Switch data center scenarios to run inference across CNN (historical test maps), LSTM, Random Forest, and the LLM Orchestrator.
            </p>
          </div>
          {loading && <span className="text-xs text-cyan-400 font-mono animate-pulse">Running 3-Agent Pipeline...</span>}
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          {SCENARIOS.map((sc) => {
            const active = datacenter.scenario === sc.id;
            return (
              <button
                key={sc.id}
                onClick={() => onSimulate({ scenario: sc.id })}
                className={`text-left p-3.5 rounded-xl border transition-all ${
                  active
                    ? 'bg-cyan-500/15 border-cyan-400/60 text-white shadow-lg shadow-cyan-500/10'
                    : 'bg-slate-900/70 border-slate-800 text-slate-300 hover:border-slate-700'
                }`}
              >
                <p className="text-xs font-bold">{sc.label}</p>
                <p className="text-[11px] text-slate-400 mt-1 leading-snug">{sc.desc}</p>
              </button>
            );
          })}
        </div>
      </Card>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard title="Active Racks" value={datacenter.active_racks} subtitle={`${datacenter.sensors_online} IoT sensors online`} icon={Server} accent="cyan" />
        <StatCard title="Inlet / Outlet Temp" value={`${datacenter.inlet_temp_c}°C / ${datacenter.outlet_temp_c}°C`} subtitle={`Ambient: ${datacenter.ambient_temp_c}°C`} icon={Activity} accent="emerald" />
        <StatCard title="Cooling Power" value={`${datacenter.cooling_power_kw} kW`} subtitle={`Chiller ${datacenter.chiller_pct}% | AHU ${datacenter.ahu_pct}%`} icon={Activity} accent="amber" />
        <StatCard title="Mean Humidity" value={`${datacenter.mean_humidity_pct}%`} subtitle="ASHRAE Target: 40% - 60%" icon={Activity} accent="violet" />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <ThermalHeatmapGrid grid={cnn.temperature_grid} title="Historical Test Sample 16×16 Thermal Grid (°C)" />
        </Card>

        <Card>
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <AlertCircle className="w-4 h-4 text-rose-400" /> Active Data Center Alerts
            </h3>
            <span className="text-xs font-mono text-slate-400">{orchestrator.alerts.length} active</span>
          </div>
          {orchestrator.alerts.length === 0 ? (
            <div className="p-6 rounded-xl bg-emerald-500/10 border border-emerald-500/20 text-center text-sm text-emerald-300">
              All racks and HVAC subsystems operating within normal ASHRAE TC 9.9 limits.
            </div>
          ) : (
            <div className="space-y-3">
              {orchestrator.alerts.map((al) => (
                <div key={al.id} className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 flex items-start justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2 mb-1">
                      <span className="text-xs font-mono text-slate-400">{al.id}</span>
                      <span className="text-xs font-semibold text-cyan-300">{al.source}</span>
                    </div>
                    <p className="text-sm text-slate-200">{al.message}</p>
                  </div>
                  <SeverityBadge severity={al.severity} />
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
