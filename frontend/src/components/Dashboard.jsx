import React, { useState, useEffect, useRef } from 'react';
import { Activity, Server, TrendingUp, CheckCircle2, Lock, Play, Loader2, Sparkles, Square, ShieldCheck, KeyRound } from 'lucide-react';
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, Legend } from 'recharts';

const API = 'http://127.0.0.1:8000';
const pct = (v) => (v === null || v === undefined ? '--' : `${(v * 100).toFixed(1)}%`);
const num = (v, d = 4) => (v === null || v === undefined ? '--' : Number(v).toFixed(d));

export default function Dashboard() {
  const [data, setData] = useState(null);
  const [backendStatus, setBackendStatus] = useState('OFFLINE');
  const [statusMsg, setStatusMsg] = useState('');
  const [launching, setLaunching] = useState(false);
  const [opts, setOpts] = useState({ num_rounds: 5, local_epochs: 1, he: true, dp: false, epsilon: 3.2 });
  const socketRef = useRef(null);

  const fetchMetrics = async () => {
    try {
      const res = await fetch(`${API}/api/metrics`);
      if (res.ok) {
        setBackendStatus('ONLINE');
        setData(await res.json());
      }
    } catch {
      setBackendStatus('OFFLINE');
    }
  };

  useEffect(() => {
    fetchMetrics();
    try {
      const socket = new WebSocket('ws://127.0.0.1:8000/ws/metrics');
      socket.onmessage = (event) => {
        try {
          setData(JSON.parse(event.data));
          setBackendStatus('ONLINE');
        } catch { /* ignore malformed frame */ }
      };
      socketRef.current = socket;
    } catch { /* REST polling below is the fallback */ }
    const interval = setInterval(fetchMetrics, 4000);
    return () => {
      clearInterval(interval);
      if (socketRef.current && socketRef.current.readyState === WebSocket.OPEN) socketRef.current.close();
    };
  }, []);

  const rounds = data?.rounds || [];
  const centralized = data?.centralized?.epochs || [];
  // Align the centralized baseline by training budget: round r of FL ~ epoch r*local_epochs centrally.
  const chartData = rounds.map((r) => {
    const c = centralized[Math.min(centralized.length, r.round * opts.local_epochs) - 1];
    return {
      round: `R${r.round}`,
      fedLoss: r.train_loss !== undefined ? Number(r.train_loss.toFixed(4)) : null,
      fedDice: r.dice_score !== undefined ? Number((r.dice_score * 100).toFixed(2)) : null,
      centralDice: c ? Number((c.dice_score * 100).toFixed(2)) : null,
    };
  });
  const latest = rounds[rounds.length - 1] || {};
  const clients = latest.clients || [];
  const privacy = data?.privacy || {};
  const running = data?.is_running || ['running', 'starting'].includes(data?.status);

  const handleLaunch = async () => {
    setLaunching(true);
    setStatusMsg('Launching the Flower server and hospital nodes...');
    try {
      const res = await fetch(`${API}/api/launch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...opts, num_clients: 3 }),
      });
      const body = await res.json();
      setStatusMsg(res.ok ? body.message : body.detail || 'Launch failed.');
      fetchMetrics();
    } catch {
      setStatusMsg('Backend API offline. Start it with `python -m backend.api`.');
    } finally {
      setLaunching(false);
    }
  };

  const handleStop = async () => {
    await fetch(`${API}/api/stop`, { method: 'POST' }).catch(() => {});
    setStatusMsg('Stopping the federated run...');
  };

  return (
    <div className="relative z-10 min-h-screen text-slate-200 pt-28 pb-20 px-6 max-w-7xl mx-auto space-y-8">

      <div className="flex flex-col lg:flex-row items-start lg:items-center justify-between gap-4 border-b border-slate-800 pb-6">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-950/80 border border-cyan-800/60 text-xs font-mono text-cyan-400 mb-2">
            <Activity className="w-3.5 h-3.5" />
            <span>FLOWER FEDAVG ENGINE</span>
          </div>
          <h1 className="text-3xl sm:text-4xl font-extrabold text-silver-gradient">Live Convergence Dashboard</h1>
          <p className="text-slate-400 text-sm">
            Streamed from the Flower strategy's round log: BraTS region Dice (mean of WT/TC/ET) from sliding-window validation on every hospital.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs">
          <label className="flex items-center gap-1.5 font-mono text-slate-300">
            Rounds
            <input type="number" min="1" max="200" value={opts.num_rounds} disabled={running}
              onChange={(e) => setOpts({ ...opts, num_rounds: Number(e.target.value) })}
              className="w-14 px-2 py-1.5 rounded-lg bg-slate-900 border border-slate-700" />
          </label>
          <label className="flex items-center gap-1.5 font-mono text-slate-300 cursor-pointer">
            <input type="checkbox" checked={opts.he} disabled={running} onChange={(e) => setOpts({ ...opts, he: e.target.checked })} />
            <KeyRound className="w-3.5 h-3.5 text-cyan-400" /> CKKS HE
          </label>
          <label className="flex items-center gap-1.5 font-mono text-slate-300 cursor-pointer">
            <input type="checkbox" checked={opts.dp} disabled={running} onChange={(e) => setOpts({ ...opts, dp: e.target.checked })} />
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" /> DP ε
          </label>
          {opts.dp && (
            <input type="number" step="0.1" min="0.1" value={opts.epsilon} disabled={running}
              onChange={(e) => setOpts({ ...opts, epsilon: Number(e.target.value) })}
              className="w-16 px-2 py-1.5 rounded-lg bg-slate-900 border border-slate-700 font-mono" />
          )}
          {running ? (
            <button onClick={handleStop} className="btn-silver text-xs flex items-center gap-2">
              <Square className="w-4 h-4 text-red-400" /><span>Stop Run</span>
            </button>
          ) : (
            <button onClick={handleLaunch} disabled={launching || backendStatus !== 'ONLINE'} className="btn-silver text-xs flex items-center gap-2">
              {launching ? <Loader2 className="w-4 h-4 animate-spin text-cyan-400" /> : <Play className="w-4 h-4 text-emerald-400" />}
              <span>Run Federated Training</span>
            </button>
          )}
          <div className="px-4 py-2 rounded-xl bg-slate-900 border border-slate-800 font-mono text-slate-300 flex items-center gap-2">
            <span className={`w-2.5 h-2.5 rounded-full ${backendStatus === 'ONLINE' ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'}`}></span>
            <Server className="w-3.5 h-3.5" />
            <span>{backendStatus === 'ONLINE' ? (running ? 'Training…' : 'Backend online') : 'Backend offline'}</span>
          </div>
        </div>
      </div>

      {statusMsg && (
        <div className="p-3 rounded-xl bg-cyan-950/60 border border-cyan-800/60 text-cyan-300 text-xs font-mono flex items-center justify-between">
          <span>{statusMsg}</span>
          <button onClick={() => setStatusMsg('')} className="text-slate-400 hover:text-white">✕</button>
        </div>
      )}

      <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-6">
        <div className="glass-card p-6 border-slate-700/80 space-y-2">
          <div className="text-slate-400 text-xs font-semibold uppercase tracking-wider">Hospitals in last round</div>
          <div className="text-3xl font-extrabold text-slate-100 font-mono">{latest.active_clients ?? 0} / {clients.length || 3}</div>
          <div className="text-xs text-slate-400">
            Round {data?.num_rounds_completed ?? 0} of {data?.num_rounds_planned ?? opts.num_rounds} · {latest.failed_clients ? `${latest.failed_clients} dropped` : 'no failures'}
          </div>
        </div>

        <div className="glass-card p-6 border-slate-700/80 space-y-2">
          <div className="text-slate-400 text-xs font-semibold uppercase tracking-wider">Global Dice (best round)</div>
          <div className="text-3xl font-extrabold text-cyan-400 font-mono">{pct(data?.best_dice_score || null)}</div>
          <div className="text-xs text-slate-400 flex items-center gap-1">
            <TrendingUp className="w-3.5 h-3.5 text-cyan-400" />
            <span>Centralized baseline: {pct(data?.centralized?.best_dice_score)}</span>
          </div>
        </div>

        <div className="glass-card p-6 border-slate-700/80 space-y-2">
          <div className="text-slate-400 text-xs font-semibold uppercase tracking-wider">Region Dice (latest)</div>
          <div className="text-lg font-extrabold text-emerald-400 font-mono">WT {pct(latest.dice_wt)}</div>
          <div className="text-xs text-slate-400 font-mono">TC {pct(latest.dice_tc)} · ET {pct(latest.dice_et)}</div>
        </div>

        <div className="glass-card p-6 border-slate-700/80 space-y-2">
          <div className="text-slate-400 text-xs font-semibold uppercase tracking-wider">Privacy</div>
          <div className="text-lg font-extrabold text-silver-gradient font-mono">
            {privacy.he_enabled ? 'CKKS' : 'Plain'} · {privacy.dp_enabled ? `ε ${num(latest.dp_epsilon, 2)}` : 'no DP'}
          </div>
          <div className="text-xs text-emerald-400 flex items-center gap-1">
            <Lock className="w-3.5 h-3.5" />
            <span>{privacy.mtls_enabled ? 'mTLS' : 'TLS'} · 0 bytes of raw MRI shared</span>
          </div>
        </div>
      </div>

      <div className="grid lg:grid-cols-12 gap-8 items-start">
        <div className="lg:col-span-8 glass-card p-6 border-slate-700/80 space-y-6">
          <div>
            <h3 className="text-lg font-bold text-slate-100">Validation Dice per Round</h3>
            <p className="text-xs text-slate-400">Federated global model vs. centralized baseline at the same training budget</p>
          </div>
          <div className="h-[320px] w-full pt-4 flex items-center justify-center">
            {chartData.length === 0 ? (
              <div className="text-center p-8 space-y-3 bg-slate-950/80 rounded-2xl border border-slate-800 max-w-md">
                <Sparkles className="w-10 h-10 text-cyan-400 mx-auto" />
                <h4 className="font-bold text-slate-200 text-sm">{running ? 'Hospitals are loading data…' : 'No federated run yet'}</h4>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Pick the privacy options and click <strong className="text-emerald-400">Run Federated Training</strong>. Each point appears when all hospitals finish evaluating that round.
                </p>
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="round" stroke="#64748b" />
                  <YAxis yAxisId="dice" stroke="#64748b" unit="%" />
                  <YAxis yAxisId="loss" orientation="right" stroke="#64748b" />
                  <Tooltip contentStyle={{ backgroundColor: '#090d16', borderColor: '#334155', borderRadius: '12px' }} />
                  <Legend />
                  <Line yAxisId="dice" type="monotone" dataKey="fedDice" name="Federated Dice (%)" stroke="#06b6d4" strokeWidth={3} dot={{ r: 4 }} connectNulls />
                  {centralized.length > 0 && (
                    <Line yAxisId="dice" type="monotone" dataKey="centralDice" name="Centralized Dice (%)" stroke="#94a3b8" strokeWidth={2} strokeDasharray="5 5" connectNulls />
                  )}
                  <Line yAxisId="loss" type="monotone" dataKey="fedLoss" name="Federated train loss" stroke="#10b981" strokeWidth={1.5} dot={false} connectNulls />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>

        <div className="lg:col-span-4 space-y-4">
          <div className="flex items-center justify-between pb-2 border-b border-slate-800">
            <h3 className="text-base font-bold text-slate-200">Hospital Nodes</h3>
            <span className="text-xs text-emerald-400 font-mono">{clients.length} reporting</span>
          </div>
          {clients.length === 0 && <p className="text-xs text-slate-400">Per-hospital telemetry appears after the first round.</p>}
          {clients.map((c) => (
            <div key={c.client_id} className="p-4 rounded-xl bg-slate-900/90 border border-slate-800 space-y-3 shadow-lg">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <div className={`w-2.5 h-2.5 rounded-full ${running ? 'bg-emerald-400 animate-pulse' : 'bg-slate-500'}`}></div>
                  <span className="font-bold text-sm text-slate-200">{c.name}</span>
                </div>
                {c.he_ciphertext_mb !== undefined && (
                  <span className="text-[11px] font-mono text-cyan-400 bg-cyan-950/80 px-2 py-0.5 rounded border border-cyan-800/60">
                    {num(c.he_ciphertext_mb, 1)} MB enc
                  </span>
                )}
              </div>
              <div className="grid grid-cols-3 gap-2 pt-2 border-t border-slate-800/80 text-[11px]">
                <div><div className="text-slate-500">Cases (train/val)</div><div className="font-mono text-slate-200 font-bold">{c.num_train ?? '--'} / {c.num_val ?? '--'}</div></div>
                <div><div className="text-slate-500">Local loss</div><div className="font-mono text-emerald-400 font-bold">{num(c.train_loss, 3)}</div></div>
                <div><div className="text-slate-500">Local Dice</div><div className="font-mono text-cyan-400 font-bold">{pct(c.dice_mean)}</div></div>
              </div>
              {c.dp_epsilon !== undefined && (
                <div className="text-[11px] font-mono text-slate-400 flex items-center gap-1">
                  <CheckCircle2 className="w-3 h-3 text-emerald-400" /> ε spent {num(c.dp_epsilon, 2)} (σ {num(c.dp_noise_multiplier, 2)})
                </div>
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
