import React, { useState, useRef, useEffect } from 'react';
import { MessageSquare, Send, Bot, User, Sparkles } from 'lucide-react';
import { Card } from '../components/SharedUI';
import { sendChatMessage } from '../api';

const QUICK_PROMPTS = [
  'Summarize the current data center state and alerts.',
  'Are there any conflicts between the 3 AI agents?',
  'What did the CNN thermal monitor detect?',
  'What is the LSTM CPU workload forecast?',
  'Explain the recommended cooling strategy and Random Forest savings.',
];

export default function ChatbotPage({ data }) {
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      content:
        'Hello! I am the **AetherDC Central LLM Assistant**. I have live access to the **CNN Thermal Monitor**, **LSTM Workload Forecaster**, **Random Forest HVAC Optimizer**, current data center metrics, and active alerts. Ask me anything!',
    },
  ]);
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const [engine, setEngine] = useState('');
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSend = async (textOverride) => {
    const text = (textOverride ?? input).trim();
    if (!text || sending) return;

    const nextHistory = [...messages, { role: 'user', content: text }];
    setMessages(nextHistory);
    if (!textOverride) setInput('');
    setSending(true);

    try {
      const res = await sendChatMessage(text, nextHistory);
      setEngine(res.engine);
      setMessages([...nextHistory, { role: 'assistant', content: res.reply }]);
    } catch {
      setMessages([
        ...nextHistory,
        { role: 'assistant', content: 'Error contacting the Central LLM Orchestrator backend.' },
      ]);
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="flex flex-col h-[calc(100vh-7rem)] space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2">
            <MessageSquare className="w-5 h-5 text-cyan-400" /> AI Data Center Chatbot
          </h2>
          <p className="text-xs text-slate-400">
            Connected to Central LLM Orchestrator • Context: CNN + LSTM + Random Forest + Live Telemetry
          </p>
        </div>
        {data && (
          <div className="text-[11px] font-mono px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-cyan-300">
            Scenario: {data.datacenter.scenario} | Mode: {data.orchestrator.action_mode}
          </div>
        )}
      </div>

      <div className="flex flex-wrap gap-2">
        {QUICK_PROMPTS.map((q) => (
          <button
            key={q}
            onClick={() => handleSend(q)}
            className="text-xs px-3 py-1.5 rounded-full bg-slate-900 hover:bg-slate-800 border border-slate-700/80 text-slate-300 flex items-center gap-1.5 transition-colors"
          >
            <Sparkles className="w-3 h-3 text-cyan-400" /> {q}
          </button>
        ))}
      </div>

      <Card className="flex-1 flex flex-col min-h-0 p-0 overflow-hidden">
        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {messages.map((m, idx) => (
            <div key={idx} className={`flex gap-3 ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
              {m.role === 'assistant' && (
                <div className="w-8 h-8 rounded-xl bg-cyan-500/15 border border-cyan-500/30 flex items-center justify-center shrink-0">
                  <Bot className="w-4 h-4 text-cyan-400" />
                </div>
              )}
              <div
                className={`max-w-[80%] rounded-2xl px-4 py-3 text-sm leading-relaxed whitespace-pre-line ${
                  m.role === 'user'
                    ? 'bg-cyan-500 text-slate-950 font-medium'
                    : 'bg-slate-900/90 border border-slate-800 text-slate-200'
                }`}
              >
                {m.content}
              </div>
              {m.role === 'user' && (
                <div className="w-8 h-8 rounded-xl bg-slate-800 border border-slate-700 flex items-center justify-center shrink-0">
                  <User className="w-4 h-4 text-slate-300" />
                </div>
              )}
            </div>
          ))}
          {sending && (
            <div className="flex items-center gap-2 text-xs text-cyan-400 font-mono">
              <Bot className="w-4 h-4 animate-pulse" /> Central LLM Orchestrator is reasoning...
            </div>
          )}
          <div ref={endRef} />
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSend();
          }}
          className="p-4 border-t border-slate-800 bg-slate-950/70 flex items-center gap-3"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask about thermal hotspots, CPU forecasts, HVAC savings, or conflicts..."
            className="flex-1 bg-slate-900 border border-slate-700 rounded-xl px-4 py-2.5 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-cyan-500"
          />
          <button
            type="submit"
            disabled={sending || !input.trim()}
            className="px-4 py-2.5 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-sm flex items-center gap-1.5 disabled:opacity-50"
          >
            <Send className="w-4 h-4" /> Send
          </button>
        </form>
      </Card>
      {engine && <p className="text-[11px] text-slate-500 font-mono text-right">Active Engine: {engine}</p>}
    </div>
  );
}
