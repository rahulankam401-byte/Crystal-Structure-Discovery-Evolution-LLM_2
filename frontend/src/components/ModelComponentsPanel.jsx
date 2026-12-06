import React from "react";
import { Atom, CheckCircle2, Dna, XCircle } from "lucide-react";

export default function ModelComponentsPanel({ modelsStatus, activeResult }) {
  const chgMeta = activeResult?.chgnet_metadata || modelsStatus?.chgnet || null;
  const evoMeta = modelsStatus?.evolution_engine || null;
  const opMeta = activeResult?.operator_metadata || activeResult?.processing_report?.operator_summary || null;

  const chgBackend = chgMeta?.active_backend || "unknown";
  const chgOk = chgBackend === "chgnet";

  return (
    <div className="glass-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-bold text-slate-100">
            Adaptive Evolutionary Engine &amp; Pretrained CHGNet Potential
          </h2>
          <p className="text-xs text-slate-400">
            Proposed Adaptive Diversity-Aware Mutation and Pymatgen structural validation paired with pretrained CHGNet v0.3.0 interatomic potential
          </p>
        </div>
        <span className="text-[11px] px-2.5 py-1 rounded-full bg-purple-500/15 border border-purple-500/35 text-purple-200 font-semibold">
          Offline Reproducible Pipeline
        </span>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* EVOLUTIONARY SEARCH + ADAPTIVE MUTATION */}
        <div className="glass-tile p-4 space-y-3 border-purple-500/30">
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-center gap-2">
              <div className="p-2 rounded-lg bg-purple-500/15 border border-purple-500/35">
                <Dna className="w-4 h-4 text-purple-300" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-slate-100">
                  Adaptive Evolutionary Optimization
                </h3>
                <p className="text-[11px] text-slate-400">
                  Main Research Contribution (Adaptive Diversity-Aware Mutation + Pymatgen Validation)
                </p>
              </div>
            </div>
            <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-500/15 text-emerald-300 border border-emerald-500/40">
              <CheckCircle2 className="w-3 h-3" /> Active
            </span>
          </div>

          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="p-2 rounded bg-black/45 border border-purple-500/15">
              <div className="text-[10px] uppercase text-slate-400">Operators</div>
              <div className="text-slate-100 font-semibold mt-0.5">
                Crystallographic Mutation &amp; Crossover
              </div>
            </div>
            <div className="p-2 rounded bg-black/45 border border-purple-500/15">
              <div className="text-[10px] uppercase text-slate-400">Adaptive σ Bounds</div>
              <div className="text-purple-200 font-semibold mt-0.5 font-mono">
                [{(evoMeta?.adaptive_sigma_range || [0.25, 2.0]).join(", ")}]
              </div>
            </div>
            <div className="p-2 rounded bg-black/45 border border-purple-500/15">
              <div className="text-[10px] uppercase text-slate-400">Accepted Proposals</div>
              <div className="text-slate-100 font-mono font-semibold mt-0.5">
                {opMeta?.successful_proposals ?? opMeta?.operator_accepted ?? 0} /{" "}
                {opMeta?.proposal_count ?? opMeta?.operator_proposals ?? 0}
              </div>
            </div>
            <div className="p-2 rounded bg-black/45 border border-purple-500/15">
              <div className="text-[10px] uppercase text-slate-400">Validation Gate</div>
              <div className="text-emerald-300 font-semibold mt-0.5">
                Pymatgen Periodic Checks
              </div>
            </div>
          </div>

          <div className="text-[11px] text-slate-300 space-y-1">
            <div>
              <strong className="text-slate-200">Strategies:</strong> Fixed Mutation vs Adaptive Diversity-Aware Mutation (adjusts σ<sub>t</sub> dynamically from population validity and structural diversity).
            </div>
            <div className="text-slate-400">
              Zero external LLM APIs or trained regression models required.
            </div>
          </div>
        </div>

        {/* CHGNET */}
        <div className="glass-tile p-4 space-y-3 border-fuchsia-500/30">
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-center gap-2">
              <div className="p-2 rounded-lg bg-fuchsia-500/15 border border-fuchsia-500/35">
                <Atom className="w-4 h-4 text-fuchsia-300" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-slate-100">CHGNET</h3>
                <p className="text-[11px] text-slate-400">
                  Pretrained Graph Neural Network Interatomic Potential
                </p>
              </div>
            </div>
            <span
              className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold ${
                chgOk
                  ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/40"
                  : "bg-amber-500/15 text-amber-300 border border-amber-500/40"
              }`}
            >
              {chgOk ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
              {chgOk ? "Pretrained Active" : chgBackend}
            </span>
          </div>

          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="p-2 rounded bg-black/45 border border-purple-500/15">
              <div className="text-[10px] uppercase text-slate-400">Checkpoint</div>
              <div className="text-slate-100 font-semibold mt-0.5 font-mono">
                {chgMeta?.pretrained_checkpoint || "chgnet_0.3.0"}
              </div>
            </div>
            <div className="p-2 rounded bg-black/45 border border-purple-500/15">
              <div className="text-[10px] uppercase text-slate-400">Device &amp; Parameters</div>
              <div className="text-fuchsia-300 font-semibold mt-0.5">
                {chgMeta?.device || "cpu"} · {chgMeta?.num_parameters ? chgMeta.num_parameters.toLocaleString() : "—"}
              </div>
            </div>
            <div className="p-2 rounded bg-black/45 border border-purple-500/15">
              <div className="text-[10px] uppercase text-slate-400">Evaluated / Cache Hits</div>
              <div className="text-slate-100 font-mono font-semibold mt-0.5">
                {chgMeta?.screening_count ?? 0} / {chgMeta?.cache_hits ?? 0} cached
              </div>
            </div>
            <div className="p-2 rounded bg-black/45 border border-purple-500/15">
              <div className="text-[10px] uppercase text-slate-400">FIRE Relaxation</div>
              <div className="text-slate-100 font-mono font-semibold mt-0.5">
                {chgMeta?.relaxation_converged_count ?? 0} converged / {chgMeta?.relaxation_count ?? 0}
              </div>
            </div>
          </div>

          <div className="text-[11px] text-slate-300 space-y-1">
            <div>
              <strong className="text-slate-200">Tasks performed:</strong> Geometry relaxation (FIRE), total/per-atom potential energy (eV/atom), atomic forces (eV/Å).
            </div>
            <div className="text-slate-400">
              Combined with normalized structural novelty and Pymatgen symmetry in evolutionary fitness; Z &gt; 94 honestly flagged unsupported.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
