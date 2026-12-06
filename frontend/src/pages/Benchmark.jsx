import React, { useEffect, useState } from "react";
import { BarChart3, Play } from "lucide-react";
import { api } from "../services/api.js";

const BENCHMARK_CHARTS = [
  { file: "validity_comparison.png", title: "Validity Rate Comparison" },
  { file: "diversity_comparison.png", title: "Structural Diversity Comparison" },
  { file: "fitness_comparison.png", title: "Fitness Comparison" },
  { file: "energy_comparison.png", title: "Minimum Potential Energy Comparison" },
  { file: "mutation_strength_vs_generation.png", title: "Mutation Strength vs. Generation" },
  { file: "unique_candidates_vs_generation.png", title: "Unique Candidates vs. Generation" },
];

export default function BenchmarkPage() {
  const [populationSize, setPopulationSize] = useState(6);
  const [generations, setGenerations] = useState(4);
  const [mutationStrength, setMutationStrength] = useState(1.0);
  const [seed, setSeed] = useState(42);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [report, setReport] = useState(null);
  const [cacheBuster, setCacheBuster] = useState(Date.now());

  useEffect(() => {
    api
      .getResults()
      .then((res) => {
        if (res.latest_benchmark) setReport(res.latest_benchmark);
      })
      .catch(() => {});
  }, []);

  const handleRunBenchmark = async () => {
    setLoading(true);
    setError("");
    try {
      const data = await api.runBenchmark({
        population_size: Number(populationSize),
        generations: Number(generations),
        initial_mutation_strength: Number(mutationStrength),
        seed: Number(seed),
      });
      setReport(data);
      setCacheBuster(Date.now());
    } catch (err) {
      setError(err.message || "Benchmark failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <div className="glass-card p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <div className="flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-cyan-400" />
            <h2 className="text-base font-bold text-white">
              Fixed vs. Adaptive Diversity-Aware Mutation Benchmark
            </h2>
          </div>
          <span className="text-xs text-cyan-300 font-medium">Paired Fair Protocol</span>
        </div>
        <p className="text-xs text-slate-400 mb-4">
          Experiment A (Fixed Mutation) and Experiment B (Adaptive Diversity-Aware Mutation) run on identical initial populations, reference crystals, seeds, candidate budgets, and evaluation rules.
        </p>

        <div className="flex flex-wrap items-end gap-3">
          <div>
            <label className="block text-[11px] font-medium text-slate-300 mb-1">Population</label>
            <input
              type="number"
              min={3}
              max={20}
              className="w-28 rounded-lg bg-[#070d1d] border border-slate-700 px-3 py-1.5 text-sm text-slate-100"
              value={populationSize}
              onChange={(e) => setPopulationSize(e.target.value)}
            />
          </div>
          <div>
            <label className="block text-[11px] font-medium text-slate-300 mb-1">Generations</label>
            <input
              type="number"
              min={1}
              max={15}
              className="w-28 rounded-lg bg-[#070d1d] border border-slate-700 px-3 py-1.5 text-sm text-slate-100"
              value={generations}
              onChange={(e) => setGenerations(e.target.value)}
            />
          </div>
          <div>
            <label className="block text-[11px] font-medium text-slate-300 mb-1">Initial σ</label>
            <input
              type="number"
              step="0.1"
              min={0.25}
              max={2.0}
              className="w-28 rounded-lg bg-[#070d1d] border border-slate-700 px-3 py-1.5 text-sm text-slate-100"
              value={mutationStrength}
              onChange={(e) => setMutationStrength(e.target.value)}
            />
          </div>
          <div>
            <label className="block text-[11px] font-medium text-slate-300 mb-1">Seed</label>
            <input
              type="number"
              className="w-28 rounded-lg bg-[#070d1d] border border-slate-700 px-3 py-1.5 text-sm text-slate-100"
              value={seed}
              onChange={(e) => setSeed(e.target.value)}
            />
          </div>
          <button
            type="button"
            disabled={loading}
            onClick={handleRunBenchmark}
            className="glow-btn rounded-lg px-4 py-2 text-sm font-semibold text-white inline-flex items-center gap-2"
          >
            <Play className="w-4 h-4" />
            {loading ? "Running Paired Benchmark..." : "Run Fair Benchmark"}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl bg-rose-500/15 border border-rose-500/40 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {report ? (
        <>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
            <div className="glass-tile p-3">
              <div className="text-[10px] uppercase text-slate-400">Targets</div>
              <div className="text-xl font-bold text-white mt-1">{report.aggregate.num_targets}</div>
            </div>
            <div className="glass-tile p-3">
              <div className="text-[10px] uppercase text-slate-400">Adaptive Wins</div>
              <div className="text-xl font-bold text-emerald-300 mt-1">{report.aggregate.adaptive_wins}</div>
            </div>
            <div className="glass-tile p-3">
              <div className="text-[10px] uppercase text-slate-400">Fixed Wins</div>
              <div className="text-xl font-bold text-slate-300 mt-1">{report.aggregate.fixed_wins}</div>
            </div>
            <div className="glass-tile p-3">
              <div className="text-[10px] uppercase text-slate-400">Mean Fitness Δ</div>
              <div className="text-xl font-bold text-cyan-300 mt-1">
                {report.aggregate.mean_fitness_delta.toFixed(4)}
              </div>
            </div>
            <div className="glass-tile p-3">
              <div className="text-[10px] uppercase text-slate-400">Mean Diversity Δ</div>
              <div className="text-xl font-bold text-sky-300 mt-1">
                {report.aggregate.mean_diversity_delta.toFixed(4)}
              </div>
            </div>
            <div className="glass-tile p-3">
              <div className="text-[10px] uppercase text-slate-400">Mean Validity Δ</div>
              <div className="text-xl font-bold text-violet-300 mt-1">
                {(report.aggregate.mean_validity_delta ?? 0).toFixed(4)}
              </div>
            </div>
          </div>

          <div className="glass-card p-4 overflow-x-auto">
            <h3 className="text-sm font-bold text-slate-100 mb-3">
              Experiment A (Fixed) vs. Experiment B (Adaptive) Breakdown
            </h3>
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                  <th className="py-2 px-2">Target</th>
                  <th className="py-2 px-2">Dataset</th>
                  <th className="py-2 px-2">Valid (Fix / Adp)</th>
                  <th className="py-2 px-2">Diversity (Fix / Adp)</th>
                  <th className="py-2 px-2">Fitness (Fix / Adp)</th>
                  <th className="py-2 px-2">Unique (Fix / Adp)</th>
                  <th className="py-2 px-2">Min E (Fix / Adp)</th>
                  <th className="py-2 px-2">Time (Fix / Adp)</th>
                  <th className="py-2 px-2">Winner</th>
                </tr>
              </thead>
              <tbody>
                {report.targets.map((row) => (
                  <tr
                    key={`${row.target_formula}_${row.dataset_name}`}
                    className="border-b border-slate-800/70"
                  >
                    <td className="py-2 px-2 font-semibold text-cyan-200">{row.target_formula}</td>
                    <td className="py-2 px-2">{row.dataset_name}</td>
                    <td className="py-2 px-2">
                      {(row.fixed_mutation.metrics.valid_rate * 100).toFixed(0)}% /{" "}
                      {(row.adaptive_mutation.metrics.valid_rate * 100).toFixed(0)}%
                    </td>
                    <td className="py-2 px-2">
                      {row.fixed_mutation.metrics.diversity.toFixed(3)} /{" "}
                      {row.adaptive_mutation.metrics.diversity.toFixed(3)}
                    </td>
                    <td className="py-2 px-2 font-semibold">
                      {row.fixed_mutation.metrics.best_fitness.toFixed(4)} /{" "}
                      {row.adaptive_mutation.metrics.best_fitness.toFixed(4)}
                    </td>
                    <td className="py-2 px-2">
                      {row.fixed_mutation.metrics.unique_structure_count} /{" "}
                      {row.adaptive_mutation.metrics.unique_structure_count}
                    </td>
                    <td className="py-2 px-2 font-mono">
                      {row.fixed_mutation.metrics.min_energy_per_atom?.toFixed(3) ?? "—"} /{" "}
                      {row.adaptive_mutation.metrics.min_energy_per_atom?.toFixed(3) ?? "—"}
                    </td>
                    <td className="py-2 px-2">
                      {row.fixed_mutation.runtime_seconds.toFixed(2)}s /{" "}
                      {row.adaptive_mutation.runtime_seconds.toFixed(2)}s
                    </td>
                    <td className="py-2 px-2">
                      <span
                        className={`px-2 py-0.5 rounded-full text-[11px] font-semibold ${
                          row.comparison.winner === "adaptive"
                            ? "bg-emerald-500/15 text-emerald-300"
                            : "bg-amber-500/15 text-amber-300"
                        }`}
                      >
                        {row.comparison.winner}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {BENCHMARK_CHARTS.map((c) => (
              <div key={c.file} className="glass-card p-4">
                <h4 className="text-xs font-bold text-slate-200 mb-2">{c.title}</h4>
                <img
                  className="w-full rounded-lg border border-slate-800 bg-white"
                  src={`${api.graphUrl(c.file)}?t=${cacheBuster}`}
                  alt={c.title}
                />
              </div>
            ))}
          </div>
        </>
      ) : (
        <div className="glass-card p-6 text-sm text-slate-400">
          Benchmark status: pending. Click &ldquo;Run Fair Benchmark&rdquo; to execute paired Fixed vs. Adaptive experiments.
        </div>
      )}
    </div>
  );
}
