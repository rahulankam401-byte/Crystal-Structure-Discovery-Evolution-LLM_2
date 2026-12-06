import React from "react";
import { BarChart3, LineChart as LineChartIcon } from "lucide-react";
import MetricsDashboard from "../components/MetricsDashboard.jsx";
import ResultsCharts from "../components/ResultsCharts.jsx";
import ModelComponentsPanel from "../components/ModelComponentsPanel.jsx";

export default function AnalysisPage({ result, recentRuns, onLoadRun, modelsStatus }) {
  const history = result?.history || [];
  const candidates = result?.top_candidates || [];
  const energyDist = result?.energy_distribution || [];
  const relaxBreakdown = result?.metrics?.relaxation_status_counts || null;

  return (
    <div className="space-y-5">
      {/* Header & Saved Runs Switcher */}
      <div className="glass-card p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-lg bg-purple-500/15 border border-purple-500/30">
              <BarChart3 className="w-4 h-4 text-purple-300" />
            </div>
            <div>
              <h2 className="text-base font-bold text-white">Scientific Discovery Analysis</h2>
              <p className="text-xs text-slate-400">
                Convergence, structural diversity, adaptive mutation dynamics, Pymatgen validity &amp; CHGNet energetics
              </p>
            </div>
          </div>

          {result && (
            <span className="px-3 py-1 rounded-full text-xs font-semibold bg-purple-500/15 border border-purple-400/35 text-purple-200">
              Active Run: {result.target_formula || result.elements_query} ·{" "}
              {result.adaptive_mutation ? "Adaptive" : "Fixed"}
            </span>
          )}
        </div>

        {recentRuns && recentRuns.length > 0 && (
          <div className="mt-4 pt-3 border-t border-purple-500/15">
            <div className="text-[11px] font-bold uppercase tracking-wider text-purple-300 mb-2">
              Analyze Saved Discovery Run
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
                  {r.target_formula || r.elements_query} ({r.dataset_name}) ·{" "}
                  {r.adaptive_mutation ? "Adaptive" : "Fixed"}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      {!result ? (
        <div className="glass-card p-10 text-center space-y-2">
          <LineChartIcon className="w-8 h-8 text-purple-400 mx-auto opacity-80" />
          <h3 className="text-sm font-bold text-slate-100">No Discovery Analysis Data Yet</h3>
          <p className="text-xs text-slate-400 max-w-lg mx-auto">
            Run a discovery experiment from the Discovery Workspace to view real generation-by-generation fitness convergence, population diversity, adaptive mutation rate, structural validity, CHGNet energy distribution, and relaxation convergence metrics.
          </p>
        </div>
      ) : (
        <>
          <MetricsDashboard result={result} />

          <ResultsCharts
            history={history}
            energyDistribution={energyDist}
            candidates={candidates}
          />

          {relaxBreakdown && (
            <div className="glass-card p-4">
              <div className="text-xs font-bold text-slate-100 mb-2.5">
                CHGNet Relaxation Convergence Breakdown
              </div>
              <div className="flex flex-wrap gap-2 text-xs">
                {Object.entries(relaxBreakdown).map(([status, count]) => (
                  <span
                    key={status}
                    className="px-3 py-1.5 rounded-lg bg-black/50 border border-purple-500/25 text-slate-200"
                  >
                    {status}: <strong className="text-purple-300">{count}</strong>
                  </span>
                ))}
              </div>
            </div>
          )}

          <ModelComponentsPanel activeResult={result} modelsStatus={modelsStatus} />
        </>
      )}
    </div>
  );
}
