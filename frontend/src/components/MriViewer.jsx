import React, { useState, useEffect } from 'react';
import { Layers, Brain, AlertTriangle, Loader2 } from 'lucide-react';

const API = 'http://127.0.0.1:8000';
const MODALITIES = [
  { id: 't2f', label: 'T2-FLAIR' },
  { id: 't1c', label: 'T1-CE' },
  { id: 't1n', label: 'T1-Native' },
  { id: 't2w', label: 'T2-Weighted' },
];
const REGIONS = [
  { key: 'WT', label: 'Whole Tumor (WT)', dot: 'bg-cyan-400', on: 'bg-cyan-950/60 border-cyan-800 text-cyan-300' },
  { key: 'TC', label: 'Tumor Core (TC)', dot: 'bg-violet-400', on: 'bg-violet-950/60 border-violet-800 text-violet-300' },
  { key: 'ET', label: 'Enhancing Tumor (ET)', dot: 'bg-emerald-400', on: 'bg-emerald-950/60 border-emerald-800 text-emerald-300' },
];
const PANELS = [
  { key: 'ground_truth', title: 'Ground Truth (radiologist)' },
  { key: 'centralized', title: 'Centralized Baseline' },
  { key: 'federated', title: 'FedMed Federated Model' },
];
const pct = (v) => (v === undefined || v === null ? '--' : `${(v * 100).toFixed(1)}%`);

function Panel({ title, panel, sliceIdx }) {
  return (
    <div className="glass-card p-4 border-slate-700/80 space-y-3">
      <div className="flex items-center justify-between border-b border-slate-800 pb-2">
        <span className="text-xs font-bold text-slate-300">{title}</span>
        {panel?.dice && (
          <span className="text-[11px] font-mono text-cyan-400 bg-cyan-950 px-2 py-0.5 rounded border border-cyan-800">
            Case Dice {pct(panel.dice.mean)}
          </span>
        )}
      </div>
      <div className="relative aspect-square rounded-xl bg-black border border-slate-800 overflow-hidden flex items-center justify-center">
        {panel ? (
          <img src={panel.image} alt={`${title}, slice ${sliceIdx}`} className="w-full h-full object-contain" style={{ imageRendering: 'pixelated' }} />
        ) : (
          <div className="text-center text-xs text-slate-500 p-6 space-y-2">
            <Brain className="w-10 h-10 mx-auto text-slate-700" />
            <div>No checkpoint yet. Train this model to see its prediction.</div>
          </div>
        )}
      </div>
      {panel && (
        <div className="text-[11px] font-mono text-slate-400 flex flex-wrap justify-between gap-2">
          {panel.dice ? <span>WT {pct(panel.dice.WT)} · TC {pct(panel.dice.TC)} · ET {pct(panel.dice.ET)}</span> : <span>Reference segmentation</span>}
          <span>Tumor {panel.tumor_volume_ml} mL</span>
        </div>
      )}
    </div>
  );
}

export default function MriViewer() {
  const [sliceIndex, setSliceIndex] = useState(78);
  const [modality, setModality] = useState('t2f');
  const [masks, setMasks] = useState({ WT: true, TC: true, ET: true });
  const [sample, setSample] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      setLoading(true);
      try {
        const q = new URLSearchParams({ slice_idx: sliceIndex, modality, wt: masks.WT, tc: masks.TC, et: masks.ET });
        const res = await fetch(`${API}/api/mri-sample?${q}`);
        const body = await res.json();
        if (cancelled) return;
        if (!res.ok) {
          setError(body.detail || `HTTP ${res.status}`);
        } else {
          setSample(body);
          setError('');
          if (body.slice_idx !== sliceIndex) setSliceIndex(body.slice_idx);
        }
      } catch {
        if (!cancelled) setError('Backend offline: start it with `python -m backend.api`.');
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    const t = setTimeout(load, 80);   // debounce slider drags
    return () => { cancelled = true; clearTimeout(t); };
  }, [sliceIndex, modality, masks]);

  const numSlices = sample?.num_slices ?? 155;

  return (
    <div className="relative z-10 min-h-screen text-slate-200 pt-28 pb-20 px-6 max-w-7xl mx-auto space-y-8">
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 border-b border-slate-800 pb-6">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-violet-950/80 border border-violet-800/60 text-xs font-mono text-violet-400 mb-2">
            <Layers className="w-3.5 h-3.5" />
            <span>3D BRAIN TUMOR SEGMENTATION</span>
          </div>
          <h1 className="text-3xl sm:text-4xl font-extrabold text-silver-gradient">3D MRI Viewer & Model Comparison</h1>
          <p className="text-slate-400 text-sm">
            A held-out test case (never seen in training): real MRI slices with the radiologist's labels and each model's sliding-window prediction.
          </p>
        </div>
        <div className="px-4 py-2 rounded-xl bg-slate-900 border border-slate-800 text-xs font-mono text-slate-300 flex items-center gap-2">
          {loading ? <Loader2 className="w-4 h-4 animate-spin text-cyan-400" /> : <Brain className="w-4 h-4 text-cyan-400" />}
          <span>{sample ? `${sample.case_id} · ${sample.dimensions.join('×')}` : 'No case loaded'}</span>
        </div>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-amber-950/50 border border-amber-800/60 text-amber-300 text-xs font-mono flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" /> {error}
        </div>
      )}

      <div className="grid lg:grid-cols-12 gap-8 items-start">
        <div className="lg:col-span-3 glass-card p-6 border-slate-700/80 space-y-6">
          <div className="space-y-3">
            <label className="text-xs font-mono text-slate-400 font-bold uppercase tracking-wider block">MRI Sequence</label>
            <div className="grid grid-cols-2 gap-2">
              {MODALITIES.map((m) => (
                <button key={m.id} onClick={() => setModality(m.id)}
                  className={`py-2 px-1 rounded-lg text-xs font-mono font-bold border ${modality === m.id ? 'bg-cyan-950 text-cyan-400 border-cyan-700' : 'bg-slate-900 text-slate-400 border-slate-800 hover:text-slate-200'}`}>
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between text-xs font-mono">
              <span className="text-slate-400 font-bold uppercase">Axial slice</span>
              <span className="text-cyan-400 font-bold">{sliceIndex} / {numSlices}</span>
            </div>
            <input type="range" min="1" max={numSlices} value={Math.min(sliceIndex, numSlices)}
              onChange={(e) => setSliceIndex(Number(e.target.value))} className="w-full accent-cyan-400 cursor-pointer" />
            <div className="text-[11px] font-mono text-slate-500">
              {sample ? (sample.slice_has_tumor ? 'Tumor present on this slice' : 'No tumor on this slice') : ''}
            </div>
          </div>

          <div className="space-y-2 pt-2 border-t border-slate-800">
            <label className="text-xs font-mono text-slate-400 font-bold uppercase tracking-wider block">Overlays</label>
            {REGIONS.map((r) => (
              <button key={r.key} onClick={() => setMasks((p) => ({ ...p, [r.key]: !p[r.key] }))}
                className={`w-full p-3 rounded-xl border text-xs font-medium flex items-center justify-between ${masks[r.key] ? r.on : 'bg-slate-900 border-slate-800 text-slate-500'}`}>
                <span className="flex items-center gap-2"><span className={`w-3 h-3 rounded-full ${r.dot}`}></span>{r.label}</span>
                <span className="font-mono text-[11px]">{masks[r.key] ? 'ON' : 'OFF'}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="lg:col-span-9 grid sm:grid-cols-3 gap-4">
          {PANELS.map((p) => (
            <Panel key={p.key} title={p.title} panel={sample?.panels?.[p.key]} sliceIdx={sliceIndex} />
          ))}
        </div>
      </div>
    </div>
  );
}
