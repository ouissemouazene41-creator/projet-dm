import React from 'react';
import { Cpu, TrendingUp } from 'lucide-react';
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, Legend } from 'recharts';
import { Card, StatCard, SeverityBadge, ProvenanceBadge } from '../components/SharedUI';

export default function WorkloadLSTMPage({ data }) {
  if (!data) return null;
  const { lstm } = data;

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2">
            <Cpu className="w-5 h-5 text-violet-400" /> CPU Workload Prediction — Stacked LSTM
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            {lstm.model_name} • Sliding Window: {lstm.window_size} steps • Test RMSE: {lstm.rmse_norm}
          </p>
          <div className="mt-2">
            <ProvenanceBadge provenance={lstm.data_provenance} />
          </div>
        </div>
        <SeverityBadge severity={lstm.severity} />
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard title="Current CPU Usage" value={`${lstm.current_cpu_pct}%`} subtitle={lstm.data_provenance?.is_original_dataset ? 'Historical dataset sample' : 'Demo fallback trace sample'} icon={Cpu} accent="cyan" />
        <StatCard title="Forecasted Average" value={`${lstm.predicted_avg_cpu_pct}%`} subtitle="Next 12 steps mean" icon={TrendingUp} accent="violet" />
        <StatCard title="Forecasted Peak" value={`${lstm.predicted_peak_cpu_pct}%`} subtitle={`Delta: ${lstm.cpu_delta_pct >= 0 ? '+' : ''}${lstm.cpu_delta_pct}%`} icon={TrendingUp} accent={lstm.spike_detected ? 'rose' : 'emerald'} />
        <StatCard title="Model Error (MAE)" value={lstm.mae_norm} subtitle={`Normalized RMSE: ${lstm.rmse_norm}`} icon={Cpu} accent="amber" />
      </div>

      <Card>
        <h3 className="text-base font-semibold text-white mb-1">Actual vs. LSTM Predicted & Multi-Step Forecast</h3>
        <p className="text-xs text-slate-400 mb-4">Historical validation fit (T-48 to T-1) and autoregressive 12-step forecast (T+1 to T+12)</p>
        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={lstm.timeline}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="step" stroke="#64748b" tick={{ fontSize: 11 }} interval={5} />
              <YAxis stroke="#64748b" tick={{ fontSize: 11 }} domain={[0, 100]} unit="%" />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '12px' }} />
              <Legend />
              <Line type="monotone" dataKey="actual_cpu" name="Actual CPU %" stroke="#06b6d4" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="predicted_cpu" name="LSTM Fit %" stroke="#a78bfa" strokeWidth={1.8} strokeDasharray="3 3" dot={false} />
              <Line type="monotone" dataKey="forecast_cpu" name="Future Forecast %" stroke="#f59e0b" strokeWidth={2.5} dot={{ r: 3 }} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Card>
    </div>
  );
}
