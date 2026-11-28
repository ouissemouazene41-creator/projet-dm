import React, { useState } from 'react';
import { Wind, Sliders, ShieldAlert } from 'lucide-react';
import { ResponsiveContainer, LineChart, Line, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Legend } from 'recharts';
import { Card, StatCard, ProvenanceBadge } from '../components/SharedUI';
import { fetchRFWithControls } from '../api';

export default function HvacRFPage({ data }) {
  const [customRf, setCustomRf] = useState(null);
  const [chiller, setChiller] = useState(data?.rf?.current_chiller_pct ?? 66);
  const [ahu, setAhu] = useState(data?.rf?.current_ahu_pct ?? 70);
  const [busy, setBusy] = useState(false);

  if (!data) return null;
  const rf = customRf || data.rf;

  const handleEvaluate = async () => {
    setBusy(true);
    try {
      const res = await fetchRFWithControls(chiller, ahu);
      setCustomRf(res);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold text-white flex items-center gap-2">
          <Wind className="w-5 h-5 text-emerald-400" /> HVAC Optimization — Dual Random Forest
        </h2>
        <p className="text-xs text-slate-400 mt-0.5">
          {rf.model_name} • 10×10 Chiller/AHU Search under Temperature Deviation Safety Limit ({rf.dev_safety_limit}°C)
        </p>
        <div className="mt-2">
          <ProvenanceBadge provenance={rf.data_provenance} />
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard title="Current Cooling Power" value={`${rf.current_power_kw} kW`} subtitle={`Chiller ${rf.current_chiller_pct}% | AHU ${rf.current_ahu_pct}%`} icon={Wind} accent="amber" />
        <StatCard title="Optimized Power" value={`${rf.optimized_power_kw} kW`} subtitle={`Optimal: Chiller ${rf.recommended_chiller_pct}% | AHU ${rf.recommended_ahu_pct}%`} icon={Wind} accent="emerald" />
        <StatCard title="Estimated Saving" value={`${rf.estimated_saving_pct}%`} subtitle={`${rf.estimated_saving_kw} kW reduction`} icon={Wind} accent="cyan" />
        <StatCard title="Temp Deviation (Safety)" value={`${rf.optimized_temp_dev}°C`} subtitle={`Safety Limit: ≤ ${rf.dev_safety_limit}°C`} icon={ShieldAlert} accent={rf.optimized_temp_dev > rf.dev_safety_limit ? 'rose' : 'emerald'} />
      </div>

      <Card>
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-4">
          <h3 className="text-base font-semibold text-white flex items-center gap-2">
            <Sliders className="w-4 h-4 text-cyan-400" /> Interactive HVAC Setpoint Tester
          </h3>
          <button
            onClick={handleEvaluate}
            disabled={busy}
            className="px-4 py-2 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold text-xs transition-colors disabled:opacity-50"
          >
            {busy ? 'Optimizing...' : 'Run Random Forest Optimizer'}
          </button>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div>
            <div className="flex justify-between text-xs mb-2">
              <span className="text-slate-300">Current Chiller Level</span>
              <span className="font-mono text-cyan-300">{chiller}%</span>
            </div>
            <input type="range" min="25" max="100" value={chiller} onChange={(e) => setChiller(Number(e.target.value))} className="w-full accent-cyan-400" />
          </div>
          <div>
            <div className="flex justify-between text-xs mb-2">
              <span className="text-slate-300">Current AHU Fan Level</span>
              <span className="font-mono text-cyan-300">{ahu}%</span>
            </div>
            <input type="range" min="30" max="100" value={ahu} onChange={(e) => setAhu(Number(e.target.value))} className="w-full accent-emerald-400" />
          </div>
        </div>
      </Card>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <h3 className="text-base font-semibold text-white mb-4">Before vs. After Cooling Power (kW)</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rf.optimization_curve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="slot" stroke="#64748b" tick={{ fontSize: 11 }} interval={3} />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '12px' }} />
                <Legend />
                <Line type="monotone" dataKey="current_pred_kw" name="Current Pred (kW)" stroke="#f59e0b" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="optimized_kw" name="RF Optimized (kW)" stroke="#10b981" strokeWidth={2.5} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <h3 className="text-base font-semibold text-white mb-4">Random Forest Feature Importance (%)</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={rf.feature_importances} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#64748b" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={100} stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '12px' }} />
                <Bar dataKey="importance" name="Importance %" fill="#06b6d4" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>
    </div>
  );
}
