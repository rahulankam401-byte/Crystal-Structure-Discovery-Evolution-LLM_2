import React from "react";
import { motion } from "framer-motion";

export function DashboardSkeleton() {
  return (
    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 animate-pulse">
      {Array.from({ length: 8 }).map((_, i) => (
        <div key={i} className="glass-tile p-3 h-20">
          <div className="h-2.5 w-20 bg-slate-700/70 rounded mb-3" />
          <div className="h-6 w-16 bg-slate-600/60 rounded" />
        </div>
      ))}
    </div>
  );
}

export default function MetricsDashboard({
  result,
  loading = false,
  showEmptyState = false,
}) {
  if (loading && !result) {
    return <DashboardSkeleton />;
  }
  if (!result && !showEmptyState) {
    return null;
  }

  const metrics = result?.metrics || {};
  const best = result?.best_candidate;

  const tiles = [
    { label: "Best Fitness [0–1]", value: best ? best.fitness.toFixed(4) : "N/A", color: "text-purple-300" },
    {
      label: "Min CHGNet Energy",
      value:
        metrics.min_energy_per_atom !== null && metrics.min_energy_per_atom !== undefined
          ? `${metrics.min_energy_per_atom.toFixed(3)} eV/at`
          : result?.chgnet_metadata?.incompatible_count > 0
          ? "Unsupported"
          : "N/A",
      color: "text-violet-300",
    },
    {
      label: "Validity Rate",
      value: metrics.valid_rate !== undefined ? `${(metrics.valid_rate * 100).toFixed(0)}%` : "N/A",
      color: "text-emerald-300",
    },
    {
      label: "Unique Structures",
      value: result ? (result.unique_candidates_count ?? metrics.unique_structure_count ?? 0) : "N/A",
      color: "text-fuchsia-300",
    },
    {
      label: "Structural Diversity",
      value: metrics.diversity !== undefined ? metrics.diversity.toFixed(3) : "N/A",
      color: "text-purple-200",
    },
    {
      label: "Relaxation Conv.",
      value: result
        ? result.processing_report?.relaxation_status
          ? `${result.processing_report.relaxation_status.converged_count}/${result.processing_report.relaxation_status.relaxation_count} conv.`
          : metrics.relaxation_success_rate !== undefined
          ? `${(metrics.relaxation_success_rate * 100).toFixed(0)}%`
          : "0%"
        : "N/A",
      color:
        (result?.processing_report?.relaxation_status?.converged_count ?? metrics.relaxation_success_rate ?? 0) > 0
          ? "text-indigo-300"
          : "text-amber-300",
    },
    {
      label: "Cache Hits",
      value: result ? (result.cache_hits ?? 0) : "N/A",
      color: "text-amber-300",
    },
    {
      label: "Runtime",
      value: result?.runtime_seconds !== undefined ? `${result.runtime_seconds.toFixed(2)}s` : "N/A",
      color: "text-slate-200",
    },
  ];

  return (
    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
      {tiles.map((t, idx) => (
        <motion.div
          key={t.label}
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.2, delay: idx * 0.03 }}
          className="glass-tile p-3"
        >
          <div className="text-[10px] uppercase tracking-wider text-slate-400">{t.label}</div>
          <div className={`text-lg font-bold mt-1 ${t.color}`}>{t.value}</div>
        </motion.div>
      ))}
    </div>
  );
}
