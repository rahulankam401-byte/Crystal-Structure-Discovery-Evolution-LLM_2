import React from "react";
import { motion } from "framer-motion";
import { ArrowRight, GitBranch } from "lucide-react";
import AdaptiveMutationPanel from "../components/AdaptiveMutationPanel.jsx";
import ResultsCharts from "../components/ResultsCharts.jsx";

const PIPELINE_STEPS = [
  "Reference Selection",
  "Initial Population",
  "Pymatgen Validation",
  "CHGNet Relaxation",
  "Diversity & Fitness",
  "Parent Selection",
  "Mutation & Crossover",
  "Adaptive σ Update",
  "Next Generation",
];

export default function EvolutionPage({ result, recentRuns, onLoadRun }) {
  const history = result?.history || [];
  const latest = history.length > 0 ? history[history.length - 1] : null;
  const candidates = result?.top_candidates || [];

  return (
    <div className="space-y-5">
      {/* Saved Runs Switcher */}
      {recentRuns && recentRuns.length > 0 && (
        <div className="glass-card p-4">
          <div className="text-xs font-bold uppercase tracking-wider text-purple-300 mb-2.5">
            Load Saved Discovery Run
          </div>
          <div className="flex flex-wrap gap-2">
            {recentRuns.slice(0, 8).map((r) => (
              <button
                key={r.run_id}
                type="button"
                onClick={() => onLoadRun(r)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition ${
                  result?.run_id === r.run_id
                    ? "bg-purple-500/25 border-purple-400 text-purple-100"
                    : "bg-black/40 border-purple-500/25 text-slate-300 hover:border-purple-400/60"
                }`}
              >
                {r.target_formula} ({r.dataset_name}) · {r.adaptive_mutation ? "Adaptive" : "Fixed"}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Animated Evolutionary Pipeline */}
      <div className="glass-card p-5">
        <div className="flex items-center gap-2 mb-4">
          <GitBranch className="w-4 h-4 text-purple-400" />
          <h2 className="text-sm font-bold text-slate-100">Evolution Engine Workflow</h2>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {PIPELINE_STEPS.map((step, idx) => (
            <React.Fragment key={step}>
              <motion.div
                initial={{ opacity: 0.7, y: 4 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.25, delay: idx * 0.04 }}
                className={`px-3 py-2 rounded-lg text-xs font-semibold border ${
                  result
                    ? "bg-purple-500/15 border-purple-400/40 text-purple-200"
                    : "bg-black/40 border-purple-500/20 text-slate-400"
                }`}
              >
                {idx + 1}. {step}
              </motion.div>
              {idx < PIPELINE_STEPS.length - 1 && (
                <ArrowRight className="w-3.5 h-3.5 text-purple-400/60 shrink-0" />
              )}
            </React.Fragment>
          ))}
        </div>

        {/* Generation KPIs */}
        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2.5 mt-5">
          <div className="glass-tile p-2.5">
            <div className="text-[10px] uppercase text-slate-400">Generation</div>
            <div className="text-lg font-bold text-white">{latest ? `G${latest.generation}` : "—"}</div>
          </div>
          <div className="glass-tile p-2.5">
            <div className="text-[10px] uppercase text-slate-400">Pop Size</div>
            <div className="text-lg font-bold text-white">{latest?.population_size ?? "—"}</div>
          </div>
          <div className="glass-tile p-2.5">
            <div className="text-[10px] uppercase text-slate-400">Validity</div>
            <div className="text-lg font-bold text-emerald-300">
              {latest ? `${(latest.valid_rate * 100).toFixed(0)}%` : "—"}
            </div>
          </div>
          <div className="glass-tile p-2.5">
            <div className="text-[10px] uppercase text-slate-400">Diversity</div>
            <div className="text-lg font-bold text-purple-300">
              {latest ? latest.diversity_score.toFixed(3) : "—"}
            </div>
          </div>
          <div className="glass-tile p-2.5">
            <div className="text-[10px] uppercase text-slate-400">Best Fitness</div>
            <div className="text-lg font-bold text-fuchsia-300">
              {latest ? latest.best_fitness.toFixed(4) : "—"}
            </div>
          </div>
          <div className="glass-tile p-2.5">
            <div className="text-[10px] uppercase text-slate-400">Mutation σ</div>
            <div className="text-lg font-bold text-amber-300">
              {latest?.mutation_strength !== undefined ? latest.mutation_strength.toFixed(3) : "—"}
            </div>
          </div>
          <div className="glass-tile p-2.5">
            <div className="text-[10px] uppercase text-slate-400">Unique Count</div>
            <div className="text-lg font-bold text-violet-300">
              {latest?.unique_candidates_total ?? result?.unique_candidates_count ?? "—"}
            </div>
          </div>
        </div>
      </div>

      {/* Adaptive Diversity-Aware Mutation Panel */}
      <AdaptiveMutationPanel result={result} />

      {/* Parent & Offspring Lineage */}
      {candidates.length > 0 && (
        <div className="glass-card p-4 overflow-x-auto">
          <h3 className="text-sm font-bold text-slate-100 mb-3">
            Parent &amp; Offspring Lineage (Top Discovered Candidates)
          </h3>
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-purple-500/20 text-[11px] uppercase text-slate-400">
                <th className="py-2 px-2">Candidate ID</th>
                <th className="py-2 px-2">Formula</th>
                <th className="py-2 px-2">Gen</th>
                <th className="py-2 px-2">Parent IDs</th>
                <th className="py-2 px-2">Operation</th>
                <th className="py-2 px-2">σ at Birth</th>
                <th className="py-2 px-2">Fitness</th>
              </tr>
            </thead>
            <tbody>
              {candidates.slice(0, 12).map((c) => (
                <tr key={c.candidate_id} className="border-b border-slate-800/60">
                  <td className="py-2 px-2 font-mono text-purple-200">{c.candidate_id}</td>
                  <td className="py-2 px-2 font-semibold">{c.formula}</td>
                  <td className="py-2 px-2">G{c.generation}</td>
                  <td className="py-2 px-2 font-mono text-slate-400">
                    {c.parent_ids && c.parent_ids.length > 0 ? c.parent_ids.join(", ") : "seed_template"}
                  </td>
                  <td className="py-2 px-2">{c.operation || c.origin}</td>
                  <td className="py-2 px-2">{c.mutation_strength?.toFixed(3) ?? "—"}</td>
                  <td className="py-2 px-2 font-bold">{c.fitness.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Interactive Analysis Charts */}
      <ResultsCharts
        history={history}
        energyDistribution={result?.energy_distribution}
        candidates={result?.top_candidates}
      />
    </div>
  );
}
