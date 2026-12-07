import React from "react";
import { motion } from "framer-motion";
import { ArrowRight, Atom, Cpu, Database, History, Sparkles } from "lucide-react";
import CrystalViewer from "../components/CrystalViewer.jsx";

export default function HomePage({
  heroStructure,
  datasetsSummary,
  modelsStatus,
  recentRuns,
  onNavigate,
  onOpenCrystal,
}) {
  const chgnet = modelsStatus?.chgnet;
  const evo = modelsStatus?.evolution_engine;
  const chgnetLoaded = Boolean(
    chgnet && (chgnet.active_backend === "chgnet" || chgnet.checkpoint?.startsWith("official_pretrained"))
  );
  const latestRun = recentRuns && recentRuns.length > 0 ? recentRuns[0] : null;

  return (
    <div className="space-y-6">
      {/* Hero Section (Purple + Black Futuristic Scientific Style) */}
      <section className="glass-card relative overflow-hidden p-6 lg:p-10 border-purple-500/30">
        {/* Animated purple background orbs & floating crystal particles */}
        <div className="pointer-events-none absolute inset-0 overflow-hidden">
          <div className="aurora-glow absolute -top-24 -left-16 w-96 h-96 rounded-full bg-purple-700/25 blur-3xl" />
          <div
            className="aurora-glow absolute -bottom-24 right-10 w-96 h-96 rounded-full bg-fuchsia-700/20 blur-3xl"
            style={{ animationDelay: "3s" }}
          />
          <span className="particle-dot absolute top-10 left-16 w-2 h-2 rounded-full bg-purple-400/70 shadow-glow" />
          <span
            className="particle-dot absolute top-28 left-1/3 w-1.5 h-1.5 rounded-full bg-fuchsia-300/70"
            style={{ animationDelay: "1.4s" }}
          />
          <span
            className="particle-dot absolute bottom-16 left-1/4 w-2.5 h-2.5 rounded-full bg-violet-400/60"
            style={{ animationDelay: "2.8s" }}
          />
          <span
            className="particle-dot absolute top-16 right-1/3 w-2 h-2 rounded-full bg-purple-300/60"
            style={{ animationDelay: "0.9s" }}
          />
        </div>

        <div className="relative grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
          <motion.div
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.35 }}
            className="lg:col-span-6 space-y-4"
          >
            <div className="inline-flex items-center gap-2 px-3.5 py-1 rounded-full bg-purple-500/15 border border-purple-400/35 text-xs font-semibold text-purple-200">
              <Atom className="w-3.5 h-3.5 text-purple-300" />
              An Evolution-Guided AI Platform for Crystal Structure Discovery
            </div>

            <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight text-white leading-[1.12]">
              Discover the Future of{" "}
              <span className="bg-gradient-to-r from-purple-300 via-fuchsia-400 to-violet-400 bg-clip-text text-transparent">
                Crystal Structures
              </span>
            </h1>

            <p className="text-sm sm:text-base text-slate-300 leading-relaxed max-w-xl">
              Generate, validate, screen and explore promising crystal structures using evolutionary crystal search,
              Pymatgen validation, pretrained CHGNet energetics and Adaptive Diversity-Aware Mutation.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-2">
              <button
                type="button"
                onClick={() => onNavigate("discovery")}
                className="glow-btn rounded-full px-6 py-3 text-sm font-bold text-white inline-flex items-center gap-2"
              >
                Start Discovery <ArrowRight className="w-4 h-4" />
              </button>
              <button
                type="button"
                onClick={() => onNavigate("gallery")}
                className="rounded-full px-6 py-3 text-sm font-semibold bg-black/50 hover:bg-purple-950/60 border border-purple-400/35 text-purple-100 transition inline-flex items-center gap-2"
              >
                <Sparkles className="w-4 h-4 text-purple-300" />
                Explore Crystal Gallery
              </button>
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, scale: 0.96 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.4, delay: 0.08 }}
            className="lg:col-span-6"
          >
            <CrystalViewer candidate={heroStructure} height={330} autoSpin compact />
            <div className="flex items-center justify-between text-[11px] text-slate-400 mt-2">
              <span>
                {heroStructure
                  ? `Real crystal lattice: ${heroStructure.formula} (${heroStructure.source || "dataset"})`
                  : "Waiting for backend crystal data"}
              </span>
              {heroStructure?.crystal_id && onOpenCrystal && (
                <button
                  type="button"
                  onClick={() => onOpenCrystal(heroStructure.crystal_id, heroStructure)}
                  className="text-purple-300 hover:text-purple-200 underline"
                >
                  Inspect Structure
                </button>
              )}
            </div>
          </motion.div>
        </div>
      </section>

      {/* Live Status Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="glass-card p-4 cursor-pointer" onClick={() => onNavigate("gallery")}>
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold text-purple-300 uppercase tracking-wider">Reference Corpus</span>
            <Database className="w-4 h-4 text-purple-400" />
          </div>
          <div className="text-2xl font-bold text-white">
            {datasetsSummary ? `${datasetsSummary.total_datasets} Datasets` : "Checking..."}
          </div>
          <div className="text-xs text-slate-400 mt-1">
            {datasetsSummary
              ? `${datasetsSummary.total_parsed} parsed structures (${(
                  datasetsSummary.overall_parse_success_rate * 100
                ).toFixed(0)}% valid)`
              : "MP-20, Perov-5, Carbon-24, MatBench"}
          </div>
        </div>

        <div className="glass-card p-4 cursor-pointer" onClick={() => onNavigate("evolution")}>
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold text-purple-300 uppercase tracking-wider">Evolution Engine</span>
            <Sparkles className="w-4 h-4 text-fuchsia-400" />
          </div>
          <div className="text-lg font-bold text-white truncate">
            Adaptive Diversity Mutation
          </div>
          <div className="mt-1">
            <span className="inline-block px-2 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-500/15 text-emerald-300">
              {evo ? `σ ∈ [${evo.adaptive_sigma_range?.join(", ")}] · Pymatgen Validated` : "Active Strategy"}
            </span>
          </div>
        </div>

        <div className="glass-card p-4 cursor-pointer" onClick={() => onNavigate("models")}>
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold text-purple-300 uppercase tracking-wider">CHGNet</span>
            <Cpu className="w-4 h-4 text-violet-400" />
          </div>
          <div className="text-lg font-bold text-white">
            {chgnetLoaded
              ? `Pretrained ${chgnet.checkpoint?.replace("official_pretrained:", "v") || "v0.3.0"}`
              : "Surrogate / Checking"}
          </div>
          <div className="text-xs text-slate-400 mt-1">
            {chgnet
              ? `Device: ${chgnet.device_used || "cpu"} · ${
                  chgnet.num_parameters ? `${chgnet.num_parameters.toLocaleString()} params` : ""
                }`
              : "Universal ML potential"}
          </div>
        </div>

        <div className="glass-card p-4 cursor-pointer" onClick={() => onNavigate("evolution")}>
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold text-purple-300 uppercase tracking-wider">Recent Experiment</span>
            <History className="w-4 h-4 text-purple-300" />
          </div>
          {latestRun ? (
            <>
              <div className="text-lg font-bold text-purple-200">
                {latestRun.target_formula} ({latestRun.dataset_name})
              </div>
              <div className="text-xs text-slate-400 mt-1">
                Fitness: <strong className="text-slate-200">{latestRun.metrics?.best_fitness?.toFixed(4) ?? "—"}</strong> ·{" "}
                {latestRun.adaptive_mutation ? "Adaptive" : "Fixed"}
              </div>
            </>
          ) : (
            <>
              <div className="text-lg font-bold text-slate-300">No Runs Yet</div>
              <div className="text-xs text-slate-400 mt-1">Launch a run in Discovery</div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
