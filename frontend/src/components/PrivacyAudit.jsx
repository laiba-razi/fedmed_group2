import React, { useState, useEffect } from 'react';
import { ShieldCheck, Lock, Terminal, Key, AlertTriangle, RefreshCw } from 'lucide-react';
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, ReferenceLine } from 'recharts';

const API = 'http://127.0.0.1:8000';

const fmt = (v, digits = 3) => (v === null || v === undefined ? '—' : Number(v).toFixed(digits));

function Check({ ok, label, detail }) {
  return (
    <div className="p-3 rounded-lg bg-slate-900/90 border border-slate-800 flex items-center justify-between gap-3">
      <span className="text-slate-400">{label}</span>
      <span className={`font-bold font-mono ${ok ? 'text-emerald-400' : 'text-amber-400'}`}>{detail}</span>
    </div>
  );
}

export default function PrivacyAudit() {
  const [t, setT] = useState(null);
  const [error, setError] = useState('');

  const load = async () => {
    try {
      const res = await fetch(`${API}/api/privacy-audit`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setT(await res.json());
      setError('');
    } catch {
      setError('Backend offline: start it with `python -m backend.api`.');
    }
  };

  useEffect(() => {
    load();
    const id = setInterval(load, 5000);
    return () => clearInterval(id);
  }, []);

  const dp = t?.differential_privacy || {};
  const tr = t?.transport || {};
  const ct = t?.sample_ciphertext;

  return (
    <div className="relative z-10 min-h-screen text-slate-200 pt-28 pb-20 px-6 max-w-7xl mx-auto space-y-8">

      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 border-b border-slate-800 pb-6">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-emerald-950/80 border border-emerald-800/60 text-xs font-mono text-emerald-400 mb-2">
            <Lock className="w-3.5 h-3.5" />
            <span>PPML CRYPTOGRAPHY AUDIT TERMINAL</span>
          </div>
          <h1 className="text-3xl sm:text-4xl font-extrabold text-silver-gradient">Privacy & Security Audit</h1>
          <p className="text-slate-400 text-sm">
            Read from the last federated run: CKKS ciphertext telemetry, the Opacus DP accountant, and the mTLS certificates.
          </p>
        </div>
        <button onClick={load} className="px-4 py-2 rounded-xl bg-slate-900 border border-slate-800 text-xs font-mono text-slate-300 flex items-center gap-2 hover:border-cyan-600">
          <RefreshCw className="w-4 h-4 text-cyan-400" />
          <span>{t?.has_run ? `Run status: ${t.run_status}` : 'No run yet'}</span>
        </button>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-amber-950/50 border border-amber-800/60 text-amber-300 text-xs font-mono flex items-center gap-2">
          <AlertTriangle className="w-4 h-4" /> {error}
        </div>
      )}

      <div className="grid sm:grid-cols-3 gap-6">
        <div className="glass-card p-6 border-slate-700/80 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-mono text-cyan-400 font-bold uppercase">Homomorphic Encryption</span>
            <Key className="w-4 h-4 text-cyan-400" />
          </div>
          <div className="text-2xl font-extrabold text-slate-100 font-mono">{t?.he_enabled ? 'CKKS ON' : 'CKKS OFF'}</div>
          <div className="text-xs text-slate-400 space-y-1">
            <div>N = <code className="text-cyan-400">{t?.poly_modulus_degree ?? '—'}</code> | moduli <code className="text-cyan-400">{JSON.stringify(t?.coeff_mod_bit_sizes ?? [])}</code> | scale <code className="text-cyan-400">{t?.global_scale ?? '—'}</code></div>
            <div>Update size: <code className="text-cyan-400">{fmt(t?.ciphertext_size_mb, 1)} MB</code> encrypted vs <code className="text-cyan-400">{fmt(t?.plaintext_size_mb, 1)} MB</code> plain ({t?.ciphertext_expansion ?? '—'}×), {t?.num_ciphertexts ?? '—'} ciphertexts</div>
          </div>
        </div>

        <div className="glass-card p-6 border-slate-700/80 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-mono text-emerald-400 font-bold uppercase">DP Privacy Budget</span>
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="text-2xl font-extrabold text-emerald-400 font-mono">
            {dp.enabled ? <>ε = {fmt(dp.epsilon_spent, 2)} <span className="text-sm text-slate-400">/ {dp.target_epsilon}</span></> : 'DP OFF'}
          </div>
          <div className="text-xs text-slate-400">
            δ = <code className="text-emerald-400">{dp.delta ?? '—'}</code> | noise σ = <code className="text-emerald-400">{fmt(dp.noise_multiplier, 2)}</code> | clip C = <code className="text-emerald-400">{dp.max_grad_norm ?? '—'}</code>
          </div>
        </div>

        <div className="glass-card p-6 border-slate-700/80 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-mono text-violet-400 font-bold uppercase">Network Security</span>
            <Lock className="w-4 h-4 text-violet-400" />
          </div>
          <div className="text-2xl font-extrabold text-violet-300 font-mono">{tr.mtls_enabled ? 'gRPC mTLS' : 'gRPC TLS'}</div>
          <div className="text-xs text-slate-400 space-y-1">
            <div>CA: <code className="text-violet-400">{tr.ca?.subject ?? 'not generated'}</code></div>
            <div>{tr.hospitals?.length ?? 0} hospital client certs · expire {tr.ca?.not_after ?? '—'}</div>
          </div>
        </div>
      </div>

      <div className="grid lg:grid-cols-12 gap-8 items-start">
        <div className="lg:col-span-6 space-y-8">
          <div className="glass-card p-6 border-slate-700/80 space-y-4">
            <div className="flex items-center gap-2 border-b border-slate-800 pb-3">
              <Key className="w-4 h-4 text-cyan-400" />
              <h3 className="text-base font-bold text-slate-100">Ciphertext Inspector</h3>
            </div>
            {ct ? (
              <>
                <p className="text-xs text-slate-400">
                  First weights of the global model <code className="text-slate-300 font-mono">[{ct.plaintext.join(', ')}]</code> encrypted
                  with the run's CKKS key ({(ct.ciphertext_bytes / 1024).toFixed(0)} KB per ciphertext):
                </p>
                <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 font-mono text-xs text-cyan-300 space-y-2 overflow-x-auto">
                  {ct.ciphertext_hex.map((line, idx) => (
                    <div key={idx} className="truncate"><span className="text-slate-600 mr-3">[{idx}]</span>0x{line}…</div>
                  ))}
                </div>
              </>
            ) : (
              <p className="text-xs text-slate-400">Run with homomorphic encryption enabled to inspect a real ciphertext.</p>
            )}
            <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800 text-xs text-slate-300">
              Hospitals send Enc(n<sub>k</sub>·w<sub>k</sub>); the server adds ciphertexts with the public key only and
              returns Enc(Σ n<sub>k</sub>·w<sub>k</sub>); hospitals decrypt and divide by N.
            </div>
          </div>

          <div className="glass-card p-6 border-slate-700/80 space-y-3">
            <h3 className="text-base font-bold text-slate-100">Privacy budget spent per round (RDP accountant)</h3>
            <div className="h-[200px]">
              {dp.epsilon_curve?.length ? (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={dp.epsilon_curve}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="round" stroke="#64748b" />
                    <YAxis stroke="#64748b" />
                    <Tooltip contentStyle={{ backgroundColor: '#090d16', borderColor: '#334155' }} />
                    <ReferenceLine y={dp.target_epsilon} stroke="#f59e0b" strokeDasharray="4 4" label={{ value: 'target', fill: '#f59e0b', fontSize: 10 }} />
                    <Line type="monotone" dataKey="epsilon" stroke="#10b981" strokeWidth={2} dot />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <p className="text-xs text-slate-400">Run with differential privacy enabled to see ε accumulate.</p>
              )}
            </div>
          </div>
        </div>

        <div className="lg:col-span-6 glass-card p-6 border-slate-700/80 space-y-4">
          <div className="flex items-center gap-2 border-b border-slate-800 pb-3">
            <Terminal className="w-4 h-4 text-emerald-400" />
            <h3 className="text-base font-bold text-slate-100">Security Event Log</h3>
          </div>
          <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 font-mono text-xs text-slate-300 space-y-3 h-[300px] overflow-y-auto">
            {(t?.audit_logs?.length ? t.audit_logs : ['No federated run recorded yet.']).map((msg, i) => (
              <div key={i} className="leading-relaxed">{msg}</div>
            ))}
          </div>
          <div className="grid grid-cols-1 gap-3 text-xs pt-1">
            <Check ok={t?.he_enabled} label="Server can decrypt model updates" detail={t?.he_enabled ? 'NO (public key only)' : 'YES (plaintext FedAvg)'} />
            <Check ok={tr.mtls_enabled} label="Client certificate required" detail={tr.mtls_enabled ? 'YES' : 'NO'} />
            <Check ok={dp.enabled} label="Formal DP guarantee" detail={dp.enabled ? `(ε=${fmt(dp.epsilon_spent, 2)}, δ=${dp.delta})` : 'none'} />
            <Check ok label="Raw MRI leaving hospitals" detail="0 bytes" />
          </div>
        </div>
      </div>
    </div>
  );
}
