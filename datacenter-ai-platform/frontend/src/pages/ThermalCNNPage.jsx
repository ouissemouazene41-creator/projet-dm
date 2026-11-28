import React from 'react';
import { Thermometer, Layers, CheckCircle2 } from 'lucide-react';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Cell } from 'recharts';
import { Card, SeverityBadge, ThermalHeatmapGrid, ProvenanceBadge } from '../components/SharedUI';

const BAR_COLORS = ['#06b6d4', '#10b981', '#f59e0b', '#ef4444'];

export default function ThermalCNNPage({ data, onSimulate }) {
  if (!data) return null;
  const { cnn } = data;

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2">
            <Thermometer className="w-5 h-5 text-cyan-400" /> Thermal Monitoring — OptimizedThermalCNN
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Pre-trained PyTorch 2D Residual CNN (`{cnn.checkpoint}`) • Historical Test Sample #{cnn.sample_index}
          </p>
          <div className="mt-2">
            <ProvenanceBadge provenance={cnn.data_provenance} />
          </div>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => onSimulate({ scenario: 'optimal', sample_index: Math.floor(Math.random() * 50) })}
            className="px-3 py-1.5 text-xs rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200"
          >
            Test Optimal Map
          </button>
          <button
            onClick={() => onSimulate({ scenario: 'hotspot', sample_index: Math.floor(Math.random() * 50) })}
            className="px-3 py-1.5 text-xs rounded-lg bg-amber-500/20 hover:bg-amber-500/30 text-amber-300 border border-amber-500/40"
          >
            Test Hotspot Map
          </button>
          <button
            onClick={() => onSimulate({ scenario: 'critical', sample_index: Math.floor(Math.random() * 50) })}
            className="px-3 py-1.5 text-xs rounded-lg bg-rose-500/20 hover:bg-rose-500/30 text-rose-300 border border-rose-500/40"
          >
            Test Critical Map
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <ThermalHeatmapGrid grid={cnn.temperature_grid} title="16×16 Server Room Temperature Map (°C)" />
          <div className="grid grid-cols-4 gap-3 mt-4 pt-4 border-t border-slate-800 text-center">
            <div>
              <p className="text-[11px] text-slate-400">Min Temp</p>
              <p className="text-sm font-bold font-mono text-cyan-300">{cnn.thermal_stats.min_temp_c}°C</p>
            </div>
            <div>
              <p className="text-[11px] text-slate-400">Mean Temp</p>
              <p className="text-sm font-bold font-mono text-white">{cnn.thermal_stats.mean_temp_c}°C</p>
            </div>
            <div>
              <p className="text-[11px] text-slate-400">Peak Temp</p>
              <p className="text-sm font-bold font-mono text-rose-400">{cnn.thermal_stats.max_temp_c}°C</p>
            </div>
            <div>
              <p className="text-[11px] text-slate-400">Hotspot Rack</p>
              <p className="text-sm font-bold font-mono text-amber-300">
                ({cnn.thermal_stats.hotspot_location.row}, {cnn.thermal_stats.hotspot_location.col})
              </p>
            </div>
          </div>
        </Card>

        <Card className="flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4">
              <h3 className="text-base font-semibold text-white flex items-center gap-2">
                <Layers className="w-4 h-4 text-cyan-400" /> ASHRAE TC 9.9 Classification
              </h3>
              <SeverityBadge severity={cnn.severity} />
            </div>
            <div className="p-4 rounded-xl bg-slate-900/90 border border-slate-800 mb-5">
              <p className="text-xs text-slate-400">CNN Predicted Regime</p>
              <div className="flex items-baseline justify-between mt-1">
                <h4 className="text-lg font-bold text-white">{cnn.predicted_class}</h4>
                <span className="text-xl font-bold font-mono text-cyan-400">{cnn.confidence}%</span>
              </div>
              <p className="text-xs text-emerald-400 flex items-center gap-1 mt-2">
                <CheckCircle2 className="w-3.5 h-3.5" /> Real PyTorch forward pass on 2×16×16 tensor
              </p>
            </div>
          </div>

          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={cnn.probabilities} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" domain={[0, 100]} stroke="#64748b" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="label" width={150} stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '12px' }} />
                <Bar dataKey="probability" name="Confidence %" radius={[0, 6, 6, 0]}>
                  {cnn.probabilities.map((entry, idx) => (
                    <Cell key={entry.class_index} fill={BAR_COLORS[idx % BAR_COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>
    </div>
  );
}
