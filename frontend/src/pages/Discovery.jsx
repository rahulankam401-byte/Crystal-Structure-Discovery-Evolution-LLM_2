import React, { useEffect, useRef, useState } from "react";
import { AlertCircle, AlertTriangle, CheckCircle2 } from "lucide-react";
import { api } from "../services/api.js";
import InputPanel from "../components/InputPanel.jsx";
import MetricsDashboard from "../components/MetricsDashboard.jsx";
import CrystalViewer from "../components/CrystalViewer.jsx";
import CandidateList from "../components/CandidateList.jsx";

export default function DiscoveryPage({
  discoveryResult,
  onResultReady,
  selectedCandidate,
  onSelectCandidate,
  onOpenCrystal,
  autoSpinViewer,
}) {
  const [selectedReference, setSelectedReference] = useState(null);
  const [running, setRunning] = useState(false);
  const [jobId, setJobId] = useState(null);
  const [progress, setProgress] = useState({
    current: 0,
    total: 0,
    percent: 0,
    stageDetail: "",
    liveBest: null,
    status: "idle",
    history: [],
  });
  const [error, setError] = useState("");
  const pollRef = useRef(null);

  useEffect(() => {
    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, []);

  const stopPolling = () => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  };

  const handleReferenceSelect = (refCrystal) => {
    setSelectedReference(refCrystal || null);
    if (!discoveryResult && refCrystal) {
      onSelectCandidate(null);
    }
  };

  const handleStart = async (payload) => {
    setError("");
    setRunning(true);
    onSelectCandidate(null);
    setProgress({
      current: 0,
      total: payload.generations,
      percent: 2,
      stageDetail: "Initializing discovery job...",
      liveBest: null,
      status: "running",
      history: [],
    });
    stopPolling();

    try {
      const started = await api.startDiscovery(payload);
      setJobId(started.job_id);

      let pollErrors = 0;
      pollRef.current = setInterval(async () => {
        try {
          const st = await api.getJobStatus(started.job_id);
          pollErrors = 0;
          setProgress({
            current: st.current_generation || 0,
            total: st.total_generations || payload.generations,
            percent: st.progress_percent ?? 0,
            stageDetail: st.stage_detail || "",
            liveBest: st.live_best_candidate || null,
            status: st.status,
            history: st.history || [],
          });

          if (st.live_best_candidate && !discoveryResult) {
            onSelectCandidate(st.live_best_candidate);
          }

          if (st.status === "completed" || st.status === "stopped") {
            stopPolling();
            setRunning(false);
            if (st.result) {
              onResultReady(st.result);
              onSelectCandidate(st.result.best_candidate || st.result.top_candidates?.[0] || null);
            }
          } else if (st.status === "failed") {
            stopPolling();
            setRunning(false);
            setError(st.error || "Discovery job failed.");
          }
        } catch (err) {
          pollErrors += 1;
          if (pollErrors >= 4) {
            stopPolling();
            setRunning(false);
            setError(err.message || "Error polling discovery status.");
          }
        }
      }, 600);
    } catch (err) {
      setRunning(false);
      setError(err.message || "Failed to start discovery job.");
    }
  };

  const handleStop = async () => {
    if (!jobId) return;
    try {
      await api.stopDiscovery(jobId);
    } catch (err) {
      setError(err.message || "Failed to stop job.");
    }
  };

  const pct =
    progress.percent > 0
      ? Math.min(100, Math.round(progress.percent))
      : progress.total > 0
      ? Math.min(100, Math.round((progress.current / progress.total) * 100))
      : 0;

  const latestProgress =
    progress.history && progress.history.length > 0
      ? progress.history[progress.history.length - 1]
      : null;

  // Initially display the selected reference crystal; after discovery show the selected candidate
  const activeViewerCrystal = selectedCandidate || (!discoveryResult ? selectedReference : null);
  const showingReference = Boolean(!selectedCandidate && !discoveryResult && selectedReference);

  const reqParams = discoveryResult?.request_parameters || null;
  const compat = discoveryResult?.compatibility_report || null;
  const selRefMeta = discoveryResult?.selected_reference || null;
  const procReport = discoveryResult?.processing_report || null;
  const opSummary = procReport?.operator_summary || null;

  return (
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
      <div className="xl:col-span-4">
        <InputPanel
          onStartDiscovery={handleStart}
          onStopDiscovery={handleStop}
          onSelectReference={handleReferenceSelect}
          running={running}
        />
      </div>

      <div className="xl:col-span-8 space-y-4">
        {error && (
          <div className="flex items-start gap-2 rounded-xl bg-rose-500/15 border border-rose-500/40 p-3 text-sm text-rose-200">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}

        {running && (
          <div className="glass-card p-4 border-purple-500/40">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs mb-2">
              <span className="font-semibold text-purple-200">
                {!selectedReference
                  ? `De novo generation running. (${jobId})`
                  : `Dataset reference found. Evolutionary discovery running (${jobId})`}
                {progress.stageDetail ? ` — ${progress.stageDetail}` : ""}
              </span>
              <span className="px-2.5 py-0.5 rounded-full bg-purple-500/20 text-purple-200 font-semibold border border-purple-400/30">
                Generation {progress.current} / {progress.total} ({pct}%)
                {progress.liveBest?.energy_per_atom !== undefined && progress.liveBest?.energy_per_atom !== null
                  ? ` · Best E=${Number(progress.liveBest.energy_per_atom).toFixed(3)} eV/at`
                  : ""}
                {latestProgress?.mutation_strength !== undefined
                  ? ` · σ=${latestProgress.mutation_strength.toFixed(3)} (${latestProgress.adaptive_regime})`
                  : ""}
              </span>
            </div>
            <div className="w-full h-2.5 rounded-full bg-black/70 border border-purple-500/25 overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-purple-500 via-violet-500 to-fuchsia-500 transition-all duration-300"
                style={{ width: `${pct}%` }}
              />
            </div>
          </div>
        )}

        {showingReference && (
          <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 rounded-xl bg-purple-500/10 border border-purple-500/30 text-xs text-purple-200">
            <span>
              Previewing compatible reference template:{" "}
              <strong>{selectedReference.formula}</strong> ({selectedReference.dataset_name} ·{" "}
              {selectedReference.atom_count} atoms · {selectedReference.material_id})
            </span>
            <span className="text-[11px] text-slate-400">
              Click Start Discovery to evolve new candidates
            </span>
          </div>
        )}

        {/* Executed Backend Processing & Compatibility Report */}
        {discoveryResult && reqParams && (
          <div className="glass-card p-3.5 border-purple-500/30 space-y-2.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 font-semibold text-purple-200">
                {procReport?.status_outcome === "generation_failed" || procReport?.status_outcome === "no_valid_candidates" ? (
                  <>
                    <AlertCircle className="w-4 h-4 text-rose-400" />
                    <span>Generation failed. ({discoveryResult.run_id})</span>
                  </>
                ) : (
                  <>
                    <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                    <span>{procReport?.status_message || "Generation successful."} ({discoveryResult.run_id})</span>
                  </>
                )}
              </div>
              <div className="flex flex-wrap gap-1.5 text-[11px]">
                <span className="px-2 py-0.5 rounded-full bg-black/55 border border-purple-500/25 text-slate-200">
                  Elements: <strong className="text-purple-300">{(reqParams.parsed_elements || []).join(" ")}</strong>
                </span>
                <span className="px-2 py-0.5 rounded-full bg-black/55 border border-purple-500/25 text-slate-200">
                  Formula: <strong>{procReport?.parsed_formula?.reduced_formula || reqParams.target_formula || "Multi-stoichiometry"}</strong>
                </span>
                <span className="px-2 py-0.5 rounded-full bg-black/55 border border-purple-500/25 text-slate-200">
                  Ref: <strong>{selRefMeta?.formula ? `${selRefMeta.formula} (${selRefMeta.dataset_name})` : "None (De novo)"}</strong>
                </span>
                <span className="px-2 py-0.5 rounded-full bg-black/55 border border-purple-500/25 text-slate-200">
                  Pop {reqParams.population_size} · Gen {reqParams.generations} · σ={Number(reqParams.initial_mutation_strength).toFixed(2)} · {reqParams.mutation_strategy}
                </span>
              </div>
            </div>

            {procReport && (
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 text-[11px]">
                <div className="rounded-lg bg-black/45 border border-purple-500/20 px-2.5 py-1.5">
                  <span className="text-slate-400">Reference Status:</span>{" "}
                  <strong className={
                    procReport.reference_compatibility === "exact_composition"
                      ? "text-emerald-300"
                      : procReport.reference_compatibility === "exact_elements" ||
                        procReport.reference_compatibility === "subset_match"
                      ? "text-purple-200"
                      : "text-slate-200"
                  }>
                    {procReport.reference_status || procReport.reference_compatibility}
                  </strong>
                  {procReport.reference_search_result?.missing_elements?.length > 0 && (
                    <span className="text-slate-400">
                      {" "}(absent from datasets: {procReport.reference_search_result.missing_elements.join(", ")})
                    </span>
                  )}
                </div>
                <div className="rounded-lg bg-black/45 border border-purple-500/20 px-2.5 py-1.5">
                  <span className="text-slate-400">Initial Generation:</span>{" "}
                  <strong className={(procReport.initial_population?.generated_count ?? 0) > 0 ? "text-purple-200" : "text-rose-300"}>
                    {(procReport.initial_population?.generated_count ?? 0) > 0
                      ? `Initial structures generated. (${procReport.initial_population.generated_count}/${procReport.initial_population.attempted_count})`
                      : "Generation failed."}
                  </strong>
                </div>
                <div className="rounded-lg bg-black/45 border border-purple-500/20 px-2.5 py-1.5">
                  <span className="text-slate-400">Pymatgen Valid:</span>{" "}
                  <strong className={(procReport.pymatgen_validation?.valid_count ?? 0) > 0 ? "text-emerald-300" : "text-rose-300"}>
                    {procReport.pymatgen_validation?.valid_count ?? 0} /{" "}
                    {(procReport.pymatgen_validation?.valid_count ?? 0) + (procReport.pymatgen_validation?.invalid_count ?? 0)}
                    {(procReport.pymatgen_validation?.valid_count ?? 0) + (procReport.pymatgen_validation?.invalid_count ?? 0) > 0
                      ? " (Pymatgen validation completed.)"
                      : ""}
                  </strong>
                </div>
                <div className="rounded-lg bg-black/45 border border-purple-500/20 px-2.5 py-1.5">
                  <span className="text-slate-400">CHGNet Status:</span>{" "}
                  <strong className={procReport.chgnet_compatibility?.supported ? "text-emerald-300" : "text-amber-300"}>
                    {!procReport.chgnet_compatibility?.supported
                      ? "CHGNet unsupported for requested elements"
                      : procReport.energy_evaluation_status === "evaluated" || procReport.energy_evaluation_status === "partially_evaluated"
                      ? `CHGNet evaluation completed. (${procReport.energy_backend})`
                      : procReport.energy_evaluation_status === "failed"
                      ? "CHGNet evaluation failed."
                      : "CHGNet not run."}
                  </strong>
                </div>
                <div className="rounded-lg bg-black/45 border border-purple-500/20 px-2.5 py-1.5">
                  <span className="text-slate-400">Relaxation:</span>{" "}
                  <strong
                    className={
                      (procReport.relaxation_status?.converged_count ?? 0) > 0
                        ? "text-emerald-300"
                        : "text-amber-300"
                    }
                  >
                    {procReport.relaxation_status?.summary ||
                      `${procReport.relaxation_status?.converged_count ?? 0} / ${procReport.relaxation_status?.relaxation_count ?? 0} converged`}
                  </strong>
                </div>
                <div className="rounded-lg bg-black/45 border border-purple-500/20 px-2.5 py-1.5">
                  <span className="text-slate-400">Valid Candidates:</span>{" "}
                  <strong className="text-purple-200">
                    {procReport.generated_candidates_count ?? 0}
                  </strong>
                  {(procReport.failed_candidates_count ?? 0) > 0 && (
                    <span className="text-rose-300">
                      {" "}({procReport.failed_candidates_count} invalid excluded)
                    </span>
                  )}
                </div>
                {(opSummary || procReport.fitness_summary) && (
                  <div className="sm:col-span-2 lg:col-span-3 rounded-lg bg-black/45 border border-purple-500/20 px-2.5 py-2 space-y-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <span className="text-slate-400">Evolutionary Search:</span>{" "}
                        <strong className="text-purple-200">
                          {opSummary?.mutation_strategy || reqParams.mutation_strategy}
                        </strong>{" "}
                        <span className="ml-1 px-1.5 py-0.5 rounded text-[10px] font-semibold bg-emerald-500/20 text-emerald-300">
                          Operators Accepted: {opSummary?.operator_accepted ?? 0} / {opSummary?.operator_proposals ?? 0}
                        </span>
                      </div>
                      {procReport.fitness_summary?.formula && (
                        <div className="text-slate-300 font-mono text-[10px]">
                          Fitness: {procReport.fitness_summary.formula}
                        </div>
                      )}
                    </div>
                    {procReport.relaxation_status?.mean_energy_delta_per_atom !== null &&
                      procReport.relaxation_status?.mean_energy_delta_per_atom !== undefined && (
                        <div className="text-[10px] text-slate-400 font-mono">
                          Relaxation ΔE mean: {procReport.relaxation_status.mean_energy_delta_per_atom} eV/at ·
                          Median f_max: {procReport.relaxation_status.median_final_max_force ?? "—"} eV/Å (limit fmax ≤ {procReport.relaxation_status.fmax_threshold ?? 0.05}, max {procReport.relaxation_status.max_steps_limit ?? 50} steps)
                        </div>
                      )}
                  </div>
                )}
              </div>
            )}

            {(procReport?.status_outcome === "generation_failed" || procReport?.status_outcome === "no_valid_candidates") && (
              <div className="rounded-lg bg-rose-500/15 border border-rose-500/40 p-2.5 text-[11px] text-rose-200 flex items-start gap-1.5">
                <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                <span>
                  <strong>Generation failed:</strong>{" "}
                  {procReport.pymatgen_validation?.sample_rejection_reasons?.[0] ||
                    "Requested composition failed Pymatgen structural or chemical valence checks. Invalid candidates were excluded rather than substituting an unrelated crystal."}
                </span>
              </div>
            )}

            {procReport?.initial_population?.underfilled && procReport?.status_outcome === "success" && (
              <div className="rounded-lg bg-purple-500/10 border border-purple-500/30 p-2.5 text-[11px] text-purple-200">
                Actual Initial Population: {procReport.initial_population.actual_population_size} / {procReport.initial_population.requested_population_size}.{" "}
                {procReport.initial_population.underfilled_reason}
              </div>
            )}

            {compat?.chgnet_notice && (
              <div className="rounded-lg bg-amber-500/10 border border-amber-500/30 p-2.5 text-[11px] text-amber-200 space-y-1">
                <div className="flex items-start gap-1.5">
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                  <span>{compat.chgnet_notice}</span>
                </div>
              </div>
            )}
          </div>
        )}

        <CrystalViewer
          candidate={activeViewerCrystal}
          height={390}
          autoSpin={autoSpinViewer}
        />

        <MetricsDashboard
          result={discoveryResult}
          loading={running}
          showEmptyState={true}
        />

        <CandidateList
          candidates={discoveryResult?.top_candidates || []}
          selectedId={selectedCandidate?.candidate_id}
          onSelect={onSelectCandidate}
          onOpenCrystal={onOpenCrystal}
        />
      </div>
    </div>
  );
}
