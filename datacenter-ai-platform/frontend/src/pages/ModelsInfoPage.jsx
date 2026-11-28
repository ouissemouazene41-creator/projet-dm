import React, { useEffect, useState } from 'react';
import { Database, Cpu, Thermometer, Wind, BrainCircuit } from 'lucide-react';
import { Card, ProvenanceBadge } from '../components/SharedUI';
import { fetchModelsInfo } from '../api';

export default function ModelsInfoPage() {
  const [info, setInfo] = useState(null);

  useEffect(() => {
    fetchModelsInfo().then(setInfo).catch(() => {});
  }, []);

  if (!info) return <p className="text-sm text-slate-400">Loading model specifications...</p>;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold text-white flex items-center gap-2">
          <Database className="w-5 h-5 text-cyan-400" /> Data & Model Information
        </h2>
        <p className="text-xs text-slate-400 mt-0.5">
          Architecture, datasets, hyperparameters, and evaluation metrics of the 3 integrated agents + Central LLM Orchestrator.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card className="space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-cyan-400 font-bold text-sm">
              <Thermometer className="w-4 h-4" /> {info.cnn.name}
            </div>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 uppercase">
              {info.cnn.status || 'loaded'}
            </span>
          </div>
          <ProvenanceBadge provenance={info.cnn.data_provenance} />
          <p className="text-xs text-slate-400 font-mono">Branch: {info.cnn.source_branch} | {info.cnn.source_file}</p>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400">Test Accuracy</span>
              <p className="text-lg font-bold font-mono text-emerald-400">{info.cnn.metrics.test_accuracy}%</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400">Macro F1-Score</span>
              <p className="text-lg font-bold font-mono text-cyan-300">{info.cnn.metrics.macro_f1}%</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400">Parameters</span>
              <p className="text-sm font-bold font-mono text-white">{info.cnn.num_parameters.toLocaleString()}</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400">Input Tensor</span>
              <p className="text-sm font-bold font-mono text-white">2 × 16 × 16 (Temp, RH)</p>
            </div>
          </div>
          <div className="text-xs text-slate-300">
            <span className="font-semibold text-slate-200">ASHRAE Classes:</span> {info.cnn.classes.join(' • ')}
          </div>
        </Card>

        <Card className="space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-violet-400 font-bold text-sm">
              <Cpu className="w-4 h-4" /> {info.lstm.name}
            </div>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 uppercase">
              {info.lstm.status || 'loaded'}
            </span>
          </div>
          <ProvenanceBadge provenance={info.lstm.data_provenance} />
          <p className="text-xs text-slate-400 font-mono">Branch: {info.lstm.source_branch} | {info.lstm.source_file}</p>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400">Test RMSE (Norm)</span>
              <p className="text-lg font-bold font-mono text-violet-300">{info.lstm.metrics.test_rmse_normalized}</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400">Test MAE (Norm)</span>
              <p className="text-lg font-bold font-mono text-cyan-300">{info.lstm.metrics.test_mae_normalized}</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400">Window Size</span>
              <p className="text-sm font-bold font-mono text-white">{info.lstm.window_size} timesteps</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400">Train / Test Samples</span>
              <p className="text-sm font-bold font-mono text-white">{info.lstm.metrics.train_samples} / {info.lstm.metrics.test_samples}</p>
            </div>
          </div>
          <p className="text-xs text-slate-300 font-mono">{info.lstm.architecture}</p>
        </Card>

        <Card className="space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-emerald-400 font-bold text-sm">
              <Wind className="w-4 h-4" /> {info.random_forest.name}
            </div>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 uppercase">
              {info.random_forest.status || 'loaded'}
            </span>
          </div>
          <ProvenanceBadge provenance={info.random_forest.data_provenance} />
          <p className="text-xs text-slate-400 font-mono">Branch: {info.random_forest.source_branch} | {info.random_forest.source_file}</p>
          <div className="grid grid-cols-3 gap-3 text-xs">
            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400">R² Score</span>
              <p className="text-lg font-bold font-mono text-emerald-400">{info.random_forest.metrics.r2_score}</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400">MAE (kW)</span>
              <p className="text-lg font-bold font-mono text-cyan-300">{info.random_forest.metrics.mae_kw}</p>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400">Safety Dev Limit</span>
              <p className="text-lg font-bold font-mono text-amber-300">{info.random_forest.metrics.dev_safety_limit}°C</p>
            </div>
          </div>
          <p className="text-xs text-slate-300">
            <span className="font-semibold">Features ({info.random_forest.features.length}):</span> {info.random_forest.features.join(', ')}
          </p>
        </Card>

        <Card className="space-y-3">
          <div className="flex items-center gap-2 text-cyan-400 font-bold text-sm">
            <BrainCircuit className="w-4 h-4" /> {info.orchestrator.name}
          </div>
          <p className="text-xs text-slate-300 leading-relaxed">
            Synthesizes CNN thermal maps, LSTM CPU forecasts, and Random Forest HVAC setpoints. Enforces ASHRAE TC 9.9 thermal safety first, resolves inter-agent conflicts, generates energy-saving recommendations, and powers the conversational AI chatbot.
          </p>
          <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 text-xs space-y-1 font-mono">
            <div>Provider: {info.orchestrator.provider} ({info.orchestrator.model})</div>
            <div>Live API Key Configured: {info.orchestrator.live_api_configured ? 'Yes' : 'No (Using Deterministic Fallback)'}</div>
            <div>Fallback Engine: Enabled</div>
          </div>
        </Card>
      </div>
    </div>
  );
}
