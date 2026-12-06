import React, { useEffect, useState } from "react";
import { Settings } from "lucide-react";
import { api } from "../services/api.js";

export default function SettingsPage({ autoSpinViewer, onToggleAutoSpin }) {
  const [cfg, setCfg] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api
      .getSettings()
      .then(setCfg)
      .catch((err) => setError(err.message));
  }, []);

  return (
    <div className="space-y-4">
      {error && (
        <div className="rounded-xl bg-rose-500/15 border border-rose-500/40 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      <div className="glass-card p-5">
        <div className="flex items-center gap-2 mb-4">
          <Settings className="w-4 h-4 text-cyan-400" />
          <h2 className="text-base font-bold text-white">Runtime &amp; Interface Settings</h2>
        </div>

        <label className="flex items-center justify-between max-w-md glass-tile p-3 text-sm text-slate-200 cursor-pointer mb-4">
          <span>Auto-rotate 3D crystal structure in Discovery Viewer</span>
          <input
            type="checkbox"
            className="h-4 w-4 accent-cyan-400"
            checked={autoSpinViewer}
            onChange={(e) => onToggleAutoSpin(e.target.checked)}
          />
        </label>

        {cfg && (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            <div className="glass-tile p-4 space-y-1.5">
              <div className="text-xs font-bold text-purple-300 uppercase mb-2">Pipeline Architecture</div>
              <div>Execution Mode: <strong>Offline (No Gemini / No CGCNN)</strong></div>
              <div>Search Strategy: <strong>Adaptive Diversity-Aware Mutation</strong></div>
              <div>Validation Gate: <strong>Pymatgen + Spglib Symmetry</strong></div>
              <div>Energy Potential: <strong>Pretrained CHGNet v0.3.0</strong></div>
              <div>
                API Keys Required: <strong className="text-emerald-300">None</strong>
              </div>
            </div>

            <div className="glass-tile p-4 space-y-1.5">
              <div className="text-xs font-bold text-violet-300 uppercase mb-2">CHGNet Configuration</div>
              <div>Backend: <strong>{cfg.chgnet.screening_backend}</strong></div>
              <div>Checkpoint: <strong>{cfg.chgnet.checkpoint}</strong></div>
              <div>Device: <strong>{cfg.chgnet.device}</strong></div>
              <div>Max Atoms: <strong>{cfg.chgnet.max_atoms}</strong></div>
              <div>Max Relax Steps: <strong>{cfg.chgnet.max_relaxation_steps}</strong> (fmax={cfg.chgnet.relaxation_fmax})</div>
            </div>

            <div className="glass-tile p-4 space-y-1.5">
              <div className="text-xs font-bold text-emerald-300 uppercase mb-2">Evolution Defaults</div>
              <div>Population Size: <strong>{cfg.evolution_defaults.population_size}</strong></div>
              <div>Generations: <strong>{cfg.evolution_defaults.generations}</strong></div>
              <div>Mutation Rate: <strong>{cfg.evolution_defaults.mutation_rate}</strong></div>
              <div>Crossover Rate: <strong>{cfg.evolution_defaults.crossover_rate}</strong></div>
              <div>Default Seed: <strong>{cfg.evolution_defaults.random_seed}</strong></div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
