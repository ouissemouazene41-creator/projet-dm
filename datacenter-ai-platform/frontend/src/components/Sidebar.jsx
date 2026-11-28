import React from 'react';
import {
  LayoutDashboard,
  Server,
  Thermometer,
  Cpu,
  Wind,
  Bot,
  Sparkles,
  MessageSquare,
  Database,
  Activity,
} from 'lucide-react';

export const NAV_ITEMS = [
  { id: 'dashboard', label: 'Main Dashboard', icon: LayoutDashboard },
  { id: 'monitoring', label: 'Data Center Monitor', icon: Server },
  { id: 'thermal', label: 'Thermal CNN', icon: Thermometer },
  { id: 'workload', label: 'CPU Workload LSTM', icon: Cpu },
  { id: 'hvac', label: 'HVAC Random Forest', icon: Wind },
  { id: 'agents', label: 'AI Agents', icon: Bot },
  { id: 'recommendations', label: 'AI Recommendations', icon: Sparkles },
  { id: 'chatbot', label: 'AI Chatbot', icon: MessageSquare },
  { id: 'models', label: 'Data & Model Info', icon: Database },
];

export default function Sidebar({ activePage, onNavigate, alertsCount, conflictsCount }) {
  return (
    <aside className="w-64 shrink-0 bg-[#080d1a] border-r border-slate-800/80 flex flex-col justify-between min-h-screen sticky top-0 h-screen">
      <div>
        <div className="px-5 py-5 border-b border-slate-800/80 flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-500 to-blue-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
            <Activity className="w-5 h-5 text-white" />
          </div>
          <div>
            <h1 className="text-sm font-bold tracking-tight text-white">AetherDC AI</h1>
            <p className="text-[11px] text-cyan-400/90 font-medium">LLM + 3-Agent Ops</p>
          </div>
        </div>

        <nav className="p-3 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                onClick={() => onNavigate(item.id)}
                className={`w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl text-sm font-medium transition-all duration-150 ${
                  active
                    ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 shadow-sm'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/50 border border-transparent'
                }`}
              >
                <span className="flex items-center gap-3">
                  <Icon className={`w-4 h-4 ${active ? 'text-cyan-400' : 'text-slate-400'}`} />
                  {item.label}
                </span>
                {item.id === 'recommendations' && conflictsCount > 0 && (
                  <span className="px-1.5 py-0.5 text-[10px] font-bold rounded-full bg-amber-500/20 text-amber-300 border border-amber-500/40">
                    {conflictsCount}
                  </span>
                )}
                {item.id === 'monitoring' && alertsCount > 0 && (
                  <span className="px-1.5 py-0.5 text-[10px] font-bold rounded-full bg-rose-500/20 text-rose-300 border border-rose-500/40">
                    {alertsCount}
                  </span>
                )}
              </button>
            );
          })}
        </nav>
      </div>

      <div className="p-4 m-3 rounded-xl bg-slate-900/80 border border-slate-800 text-xs">
        <div className="flex items-center gap-2 text-emerald-400 font-semibold mb-1">
          <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
          3 Agents Connected
        </div>
        <p className="text-slate-400 leading-relaxed">
          CNN + LSTM + Random Forest orchestrated by Central LLM.
        </p>
      </div>
    </aside>
  );
}
