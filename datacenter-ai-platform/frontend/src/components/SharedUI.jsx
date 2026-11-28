import React from 'react';

export function Card({ children, className = '' }) {
  return (
    <div className={`bg-[#0d1426]/90 border border-slate-800/80 rounded-2xl p-5 shadow-xl shadow-black/20 ${className}`}>
      {children}
    </div>
  );
}

export function StatCard({ title, value, subtitle, icon: Icon, accent = 'cyan', badge }) {
  const accentMap = {
    cyan: 'text-cyan-400 bg-cyan-500/10 border-cyan-500/20',
    emerald: 'text-emerald-400 bg-emerald-500/10 border-emerald-500/20',
    amber: 'text-amber-400 bg-amber-500/10 border-amber-500/20',
    rose: 'text-rose-400 bg-rose-500/10 border-rose-500/20',
    violet: 'text-violet-400 bg-violet-500/10 border-violet-500/20',
  };
  return (
    <Card className="hover:border-slate-700/80 transition-colors">
      <div className="flex items-start justify-between">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">{title}</p>
          <p className="text-2xl font-bold text-white mt-1.5 font-mono">{value}</p>
          {subtitle && <p className="text-xs text-slate-400 mt-1">{subtitle}</p>}
        </div>
        {Icon && (
          <div className={`p-2.5 rounded-xl border ${accentMap[accent] || accentMap.cyan}`}>
            <Icon className="w-5 h-5" />
          </div>
        )}
      </div>
      {badge && <div className="mt-3 pt-3 border-t border-slate-800/70 text-xs">{badge}</div>}
    </Card>
  );
}

export function SeverityBadge({ severity }) {
  const styles = {
    critical: 'bg-rose-500/15 text-rose-300 border-rose-500/40',
    high: 'bg-rose-500/15 text-rose-300 border-rose-500/40',
    warning: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
    medium: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
    info: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40',
    low: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40',
    normal: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
    optimal: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
  };
  const key = (severity || 'normal').toLowerCase();
  return (
    <span className={`px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide rounded-full border ${styles[key] || styles.normal}`}>
      {severity}
    </span>
  );
}

export function ProvenanceBadge({ provenance }) {
  if (!provenance) return null;
  const isFullOriginal = provenance.is_original_weights && provenance.is_original_dataset;
  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium rounded-lg border ${
        isFullOriginal
          ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30'
          : 'bg-amber-500/10 text-amber-300 border-amber-500/30'
      }`}
    >
      <span className={`w-1.5 h-1.5 rounded-full ${isFullOriginal ? 'bg-emerald-400' : 'bg-amber-400'}`} />
      {provenance.source_label}
    </span>
  );
}

export function ThermalHeatmapGrid({ grid, title = '16×16 Thermal Map (°C)' }) {
  if (!grid || !grid.length) return null;

  const getColor = (temp) => {
    if (temp < 20) return '#0ea5e9';
    if (temp < 22) return '#06b6d4';
    if (temp < 25) return '#10b981';
    if (temp < 27) return '#84cc16';
    if (temp < 30) return '#f59e0b';
    if (temp < 32) return '#f97316';
    return '#ef4444';
  };

  return (
    <div>
      <div className="flex items-center justify-between mb-3">
        <h4 className="text-sm font-semibold text-slate-200">{title}</h4>
        <div className="flex items-center gap-2 text-[11px] text-slate-400">
          <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm bg-[#06b6d4]" /> &lt;22°C</span>
          <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm bg-[#10b981]" /> 22-27°C</span>
          <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm bg-[#f59e0b]" /> 27-32°C</span>
          <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm bg-[#ef4444]" /> &gt;32°C</span>
        </div>
      </div>
      <div className="grid grid-cols-16 gap-0.5 bg-slate-950 p-2 rounded-xl border border-slate-800" style={{ gridTemplateColumns: 'repeat(16, minmax(0, 1fr))' }}>
        {grid.map((row, rIdx) =>
          row.map((val, cIdx) => (
            <div
              key={`${rIdx}-${cIdx}`}
              title={`Rack (${rIdx}, ${cIdx}): ${val}°C`}
              className="aspect-square rounded-[2px] transition-transform hover:scale-125 hover:z-10 cursor-crosshair"
              style={{ backgroundColor: getColor(val) }}
            />
          ))
        )}
      </div>
    </div>
  );
}
