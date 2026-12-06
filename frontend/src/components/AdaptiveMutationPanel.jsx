import React from "react";
import { Activity, ShieldCheck, Sliders, Zap } from "lucide-react";

const RULES = [
  {
    id: "low_validity_dampen",
    title: "Low Validity (v_t < 0.65)",
    effect: "Reduce mutation strength σ",
    detail: "σ_{t+1} = σ_t · (1 − 0.65(0.65 − v_t)) to restore geometric/chemical validity",
    accent: "border-rose-500/40 bg-rose-500/10 text-rose-200",
  },
  {
    id: "low_diversity_boost",
    title: "High Validity & Low Diversity (v_t ≥ 0.85, d_t < 0.25)",
    effect: "Increase mutation strength σ",
    detail: "σ_{t+1} = σ_t + 0.90(0.25 − d_t) + 0.10 to escape structural collapse",
    accent: "border-amber-500/40 bg-amber-500/10 text-amber-200",
  },
  {
    id: "good_exploit_refine",
    title: "Good Validity & Diversity (v_t ≥ 0.65, d_t ≥ 0.40)",
    effect: "Maintain / moderately reduce σ",
    detail: "σ_{t+1} = 0.92 · σ_t for fine-grained basin exploitation",
    accent: "border-emerald-500/40 bg-emerald-500/10 text-emerald-200",
  },
];

export default function AdaptiveMutationPanel({ result }) {
  const history = result?.history || [];
  const latest = history.length > 0 ? history[history.length - 1] : null;
  const isAdaptive = result?.adaptive_mutation ?? true;

  const width = 500;
  const height = 165;
  const padL = 44;
  const padR = 16;
  const padT = 18;
  const padB = 26;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const strengths = history.map((h) => h.mutation_strength ?? 1.0);
  const minS = strengths.length ? Math.min(0.2, ...strengths) : 0.2;
  const maxS = strengths.length ? Math.max(2.0, ...strengths) : 2.0;
  const xPos = (idx) =>
    history.length <= 1 ? padL + innerW / 2 : padL + (idx / (history.length - 1)) * innerW;
  const yPos = (v) => padT + innerH - ((v - minS) / Math.max(0.1, maxS - minS)) * innerH;

  return (
    <div className="glass-card p-5 border-cyan-500/25">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
        <div className="flex items-center gap-2.5">
          <div className="p-2 rounded-lg bg-cyan-500/15 border border-cyan-500/30">
            <Sliders className="w-4 h-4 text-cyan-400" />
          </div>
          <div>
            <h3 className="text-base font-bold text-slate-100">
              Adaptive Diversity-Aware Mutation (Primary Research Contribution)
            </h3>
            <p className="text-xs text-slate-400">
              Bounded feedback controller (|Δσ| ≤ 0.25, σ ∈ [0.25, 2.00]) driven by population validity &amp; diversity
            </p>
          </div>
        </div>
        <span
          className={`px-3 py-1 rounded-full text-xs font-semibold border ${
            isAdaptive
              ? "bg-cyan-500/15 text-cyan-300 border-cyan-500/40"
              : "bg-slate-800 text-slate-300 border-slate-700"
          }`}
        >
          {isAdaptive ? "Adaptive Mode ON" : "Fixed Mutation Mode"}
        </span>
      </div>

      {/* Live state tiles */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-4">
        <div className="glass-tile p-3">
          <div className="text-[10px] uppercase tracking-wider text-slate-400 flex items-center gap-1">
            <ShieldCheck className="w-3 h-3 text-emerald-400" /> Current Validity
          </div>
          <div className="text-xl font-bold text-emerald-300 mt-1">
            {latest ? `${(latest.valid_rate * 100).toFixed(0)}%` : "—"}
          </div>
        </div>
        <div className="glass-tile p-3">
          <div className="text-[10px] uppercase tracking-wider text-slate-400 flex items-center gap-1">
            <Activity className="w-3 h-3 text-cyan-400" /> Current Diversity
          </div>
          <div className="text-xl font-bold text-cyan-300 mt-1">
            {latest ? latest.diversity_score.toFixed(4) : "—"}
          </div>
        </div>
        <div className="glass-tile p-3">
          <div className="text-[10px] uppercase tracking-wider text-slate-400 flex items-center gap-1">
            <Zap className="w-3 h-3 text-amber-400" /> Mutation Strength σ
          </div>
          <div className="text-xl font-bold text-amber-300 mt-1">
            {latest?.mutation_strength !== undefined ? latest.mutation_strength.toFixed(3) : "—"}
          </div>
        </div>
        <div className="glass-tile p-3">
          <div className="text-[10px] uppercase tracking-wider text-slate-400">Active Regime</div>
          <div className="text-sm font-bold text-violet-300 mt-1.5">
            {latest?.adaptive_regime || "awaiting run"}
          </div>
        </div>
      </div>

      {/* Control logic cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mb-4">
        {RULES.map((rule) => {
          const active = latest?.adaptive_regime === rule.id;
          return (
            <div
              key={rule.id}
              className={`rounded-xl border p-3 transition ${
                active
                  ? `${rule.accent} ring-1 ring-cyan-400/50`
                  : "border-slate-800 bg-slate-900/50 text-slate-300"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-bold">{rule.title}</span>
                {active && (
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-200 font-semibold">
                    ACTIVE
                  </span>
                )}
              </div>
              <div className="text-xs font-semibold text-cyan-300 mt-1">→ {rule.effect}</div>
              <div className="text-[11px] text-slate-400 mt-1 font-mono">{rule.detail}</div>
            </div>
          );
        })}
      </div>

      {/* Mutation Strength across Generations chart + values */}
      {history.length > 0 && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-center">
          <div className="glass-tile p-3">
            <div className="text-xs font-semibold text-slate-200 mb-2">
              Mutation Strength σ Across Generations
            </div>
            <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto">
              {[0, 0.5, 1].map((f) => {
                const y = padT + innerH * (1 - f);
                const val = minS + (maxS - minS) * f;
                return (
                  <g key={f}>
                    <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#1e293b" strokeWidth="1" />
                    <text x={padL - 6} y={y + 4} textAnchor="end" fontSize="10" fill="#94a3b8">
                      {val.toFixed(2)}
                    </text>
                  </g>
                );
              })}
              <polyline
                fill="none"
                stroke="#f59e0b"
                strokeWidth="2.6"
                points={strengths.map((s, idx) => `${xPos(idx)},${yPos(s)}`).join(" ")}
              />
              {strengths.map((s, idx) => (
                <g key={idx}>
                  <circle cx={xPos(idx)} cy={yPos(s)} r="4" fill="#f59e0b" />
                  <text
                    x={xPos(idx)}
                    y={height - 6}
                    textAnchor="middle"
                    fontSize="10"
                    fill="#94a3b8"
                  >
                    G{history[idx].generation}
                  </text>
                </g>
              ))}
            </svg>
          </div>

          <div className="glass-tile p-3 overflow-x-auto">
            <div className="text-xs font-semibold text-slate-200 mb-2">
              Backend Mutation Updates by Generation
            </div>
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[10px] uppercase text-slate-400">
                  <th className="py-1.5 px-2">Gen</th>
                  <th className="py-1.5 px-2">Validity</th>
                  <th className="py-1.5 px-2">Diversity</th>
                  <th className="py-1.5 px-2">σ Strength</th>
                  <th className="py-1.5 px-2">Control Regime</th>
                </tr>
              </thead>
              <tbody>
                {history.map((h) => (
                  <tr key={h.generation} className="border-b border-slate-800/60">
                    <td className="py-1.5 px-2 font-semibold">G{h.generation}</td>
                    <td className="py-1.5 px-2">{(h.valid_rate * 100).toFixed(0)}%</td>
                    <td className="py-1.5 px-2">{h.diversity_score.toFixed(4)}</td>
                    <td className="py-1.5 px-2 font-bold text-amber-300">
                      {h.mutation_strength?.toFixed(3)}
                    </td>
                    <td className="py-1.5 px-2 text-cyan-300 font-mono text-[11px]">
                      {h.adaptive_regime}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
