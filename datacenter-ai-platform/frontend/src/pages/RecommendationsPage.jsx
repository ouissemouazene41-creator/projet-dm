import React, { useState } from 'react';
import { Sparkles, ShieldCheck, AlertTriangle, Check } from 'lucide-react';
import { Card, SeverityBadge } from '../components/SharedUI';

export default function RecommendationsPage({ data }) {
  const [appliedIds, setAppliedIds] = useState({});

  if (!data) return null;
  const { orchestrator } = data;

  const toggleApply = (id) => {
    setAppliedIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold text-white flex items-center gap-2">
          <Sparkles className="w-5 h-5 text-cyan-400" /> AI Recommendations & LLM Arbitration
        </h2>
        <p className="text-xs text-slate-400 mt-0.5">
          Unified decision-making layer balancing ASHRAE thermal safety, predicted CPU load, and HVAC energy savings.
        </p>
      </div>

      <Card className="border-cyan-500/30">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-5 h-5 text-cyan-400" />
            <h3 className="text-base font-bold text-white">{orchestrator.summary_headline}</h3>
          </div>
          <div className="flex items-center gap-2">
            <SeverityBadge severity={orchestrator.priority_level} />
            <span className="text-xs font-mono px-2.5 py-1 rounded-lg bg-slate-900 border border-slate-800 text-slate-300">
              {orchestrator.action_mode}
            </span>
          </div>
        </div>
        <p className="text-sm text-slate-300 whitespace-pre-line leading-relaxed bg-slate-950/60 p-4 rounded-xl border border-slate-800/80">
          {orchestrator.explanation}
        </p>
      </Card>

      {orchestrator.conflicts.length > 0 && (
        <Card className="border-amber-500/30">
          <h3 className="text-base font-semibold text-amber-300 flex items-center gap-2 mb-3">
            <AlertTriangle className="w-4 h-4" /> Detected Inter-Agent Conflicts ({orchestrator.conflicts.length})
          </h3>
          <div className="space-y-3">
            {orchestrator.conflicts.map((c) => (
              <div key={c.id} className="p-4 rounded-xl bg-amber-500/10 border border-amber-500/30">
                <div className="flex items-center justify-between mb-1">
                  <span className="text-xs font-bold text-amber-300">{c.id}</span>
                  <SeverityBadge severity={c.severity} />
                </div>
                <p className="text-xs text-slate-200 mb-1.5">{c.description}</p>
                <p className="text-xs text-cyan-300 font-medium">LLM Arbitration: {c.resolution}</p>
              </div>
            ))}
          </div>
        </Card>
      )}

      <div className="space-y-3">
        <h3 className="text-base font-semibold text-white">Prioritized Action Plan</h3>
        {orchestrator.recommendations.map((rec) => {
          const applied = !!appliedIds[rec.id];
          return (
            <Card key={rec.id} className="flex flex-col md:flex-row md:items-center justify-between gap-4">
              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-mono text-slate-400">{rec.id}</span>
                  <span className="text-xs px-2 py-0.5 rounded bg-slate-800 text-slate-300">{rec.category}</span>
                  <SeverityBadge severity={rec.priority} />
                </div>
                <h4 className="text-sm font-bold text-white">{rec.title}</h4>
                <p className="text-xs text-slate-400">{rec.rationale}</p>
              </div>
              <div className="flex items-center gap-4 shrink-0">
                <div className="text-right">
                  <p className="text-xs text-slate-400">Impact</p>
                  <p className="text-sm font-bold font-mono text-emerald-400">
                    {rec.impact_pct > 0 ? `-${rec.impact_pct}%` : 'Safety'} ({rec.impact_kw} kW)
                  </p>
                </div>
                <button
                  onClick={() => toggleApply(rec.id)}
                  className={`px-3.5 py-2 rounded-xl text-xs font-semibold flex items-center gap-1.5 transition-colors ${
                    applied
                      ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                      : 'bg-cyan-500 hover:bg-cyan-400 text-slate-950'
                  }`}
                >
                  {applied ? <><Check className="w-3.5 h-3.5" /> Applied</> : 'Apply Action'}
                </button>
              </div>
            </Card>
          );
        })}
      </div>
    </div>
  );
}
