import React, { useEffect, useState } from 'react';
import { RefreshCw, BrainCircuit } from 'lucide-react';
import Sidebar from './components/Sidebar';
import DashboardPage from './pages/DashboardPage';
import MonitoringPage from './pages/MonitoringPage';
import ThermalCNNPage from './pages/ThermalCNNPage';
import WorkloadLSTMPage from './pages/WorkloadLSTMPage';
import HvacRFPage from './pages/HvacRFPage';
import AgentsPage from './pages/AgentsPage';
import RecommendationsPage from './pages/RecommendationsPage';
import ChatbotPage from './pages/ChatbotPage';
import ModelsInfoPage from './pages/ModelsInfoPage';
import { fetchDashboard, simulateScenario } from './api';

export default function App() {
  const [activePage, setActivePage] = useState('dashboard');
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadData = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await fetchDashboard();
      setData(res);
    } catch (err) {
      setError('Cannot connect to FastAPI backend on port 8000. Make sure the backend server is running.');
    } finally {
      setLoading(false);
    }
  };

  const handleSimulate = async (payload) => {
    setLoading(true);
    try {
      const res = await simulateScenario(payload);
      setData(res);
    } catch {
      setError('Simulation request failed.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const renderPage = () => {
    if (error) {
      return (
        <div className="p-6 rounded-2xl bg-rose-500/10 border border-rose-500/30 text-rose-200 text-sm">
          {error}
        </div>
      );
    }
    if (!data && loading) {
      return <div className="text-sm text-slate-400 animate-pulse">Loading 3 AI agents and Central LLM Orchestrator...</div>;
    }

    switch (activePage) {
      case 'dashboard':
        return <DashboardPage data={data} onNavigate={setActivePage} />;
      case 'monitoring':
        return <MonitoringPage data={data} onSimulate={handleSimulate} loading={loading} />;
      case 'thermal':
        return <ThermalCNNPage data={data} onSimulate={handleSimulate} />;
      case 'workload':
        return <WorkloadLSTMPage data={data} />;
      case 'hvac':
        return <HvacRFPage data={data} />;
      case 'agents':
        return <AgentsPage data={data} onRefresh={loadData} loading={loading} onNavigate={setActivePage} />;
      case 'recommendations':
        return <RecommendationsPage data={data} />;
      case 'chatbot':
        return <ChatbotPage data={data} />;
      case 'models':
        return <ModelsInfoPage />;
      default:
        return <DashboardPage data={data} onNavigate={setActivePage} />;
    }
  };

  return (
    <div className="min-h-screen flex bg-[#060913] text-slate-100">
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
        alertsCount={data?.orchestrator?.alerts?.length || 0}
        conflictsCount={data?.orchestrator?.conflicts_count || 0}
      />
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-16 border-b border-slate-800/80 bg-[#080d1a]/80 backdrop-blur px-6 flex items-center justify-between sticky top-0 z-20">
          <div className="flex items-center gap-3">
            <BrainCircuit className="w-4 h-4 text-cyan-400" />
            <span className="text-xs font-medium text-slate-300">
              Active Scenario: <strong className="text-cyan-300 uppercase font-mono">{data?.datacenter?.scenario || 'nominal'}</strong>
            </span>
          </div>
          <div className="flex items-center gap-3">
            <select
              value={data?.datacenter?.scenario || 'nominal'}
              onChange={(e) => handleSimulate({ scenario: e.target.value })}
              className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-cyan-500"
            >
              <option value="optimal">Scenario: Optimal / Cold</option>
              <option value="nominal">Scenario: Nominal ASHRAE</option>
              <option value="hotspot">Scenario: Localized Hotspot</option>
              <option value="high_load">Scenario: High CPU Surge</option>
              <option value="critical">Scenario: Critical Overheat</option>
            </select>
            <button
              onClick={loadData}
              disabled={loading}
              className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 flex items-center gap-1.5"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} /> Refresh
            </button>
          </div>
        </header>

        <main className="flex-1 p-6 max-w-[1440px] w-full mx-auto">
          {renderPage()}
        </main>
      </div>
    </div>
  );
}
