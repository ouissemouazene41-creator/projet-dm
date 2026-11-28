const API_BASE = '/api';

export async function fetchDashboard() {
  const res = await fetch(`${API_BASE}/dashboard`);
  if (!res.ok) throw new Error('Failed to load dashboard state');
  return res.json();
}

export async function simulateScenario(payload) {
  const res = await fetch(`${API_BASE}/scenarios/simulate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error('Failed to simulate scenario');
  return res.json();
}

export async function fetchRFWithControls(chiller, ahu) {
  const params = new URLSearchParams();
  if (chiller !== undefined) params.set('chiller', chiller);
  if (ahu !== undefined) params.set('ahu', ahu);
  const res = await fetch(`${API_BASE}/agents/random-forest?${params.toString()}`);
  if (!res.ok) throw new Error('Failed to evaluate Random Forest');
  return res.json();
}

export async function fetchModelsInfo() {
  const res = await fetch(`${API_BASE}/models/info`);
  if (!res.ok) throw new Error('Failed to fetch model info');
  return res.json();
}

export async function sendChatMessage(message, history) {
  const res = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, history }),
  });
  if (!res.ok) throw new Error('Chat request failed');
  return res.json();
}
