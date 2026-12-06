import React, { useEffect, useMemo, useState } from "react";
import { AlertCircle, AlertTriangle, CheckCircle2, Play, Sparkles, Square } from "lucide-react";
import { api } from "../services/api.js";

const DATASET_LABELS = {
  mp20: "MP-20",
  perov_5: "Perov-5",
  carbon_24: "Carbon-24",
  matbench_mp_gap: "MatBench MP Gap",
};

export default function InputPanel({
  onStartDiscovery,
  onStopDiscovery,
  onSelectReference,
  running,
}) {
  // Single source of truth for chemical input (elements, element lists, or chemical formulas)
  const [elementsQuery, setElementsQuery] = useState("Li Fe O");
  const [referenceCrystalId, setReferenceCrystalId] = useState("");
  const [refCatalog, setRefCatalog] = useState({
    references: [],
    notice: "",
    native_match_count: 0,
    match_mode: "",
    match_category: "",
    missing_elements: [],
    integer_formula: null,
    supercell_atom_count: null,
  });
  const [liveValidation, setLiveValidation] = useState(null);
  const [loadingLookup, setLoadingLookup] = useState(false);

  const [populationSize, setPopulationSize] = useState(6);
  const [generations, setGenerations] = useState(3);
  const [mutationStrength, setMutationStrength] = useState(1.0);
  const [adaptiveMutation, setAdaptiveMutation] = useState(true);

  const [validationError, setValidationError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  // Live Pymatgen-backed validation + multi-dataset reference search
  useEffect(() => {
    const q = elementsQuery.trim();
    if (!q) {
      setLiveValidation(null);
      setRefCatalog({
        references: [],
        notice: "Enter any periodic-table element, element list, or chemical formula.",
        native_match_count: 0,
        match_mode: "",
        match_category: "",
        missing_elements: [],
        integer_formula: null,
        supercell_atom_count: null,
      });
      if (onSelectReference) onSelectReference(null);
      return;
    }

    let cancelled = false;
    setLoadingLookup(true);
    const timer = setTimeout(() => {
      Promise.all([
        api.validateInput({ elements_query: q }),
        api.getReferences("auto", q, "", 12),
      ])
        .then(([valRes, refRes]) => {
          if (cancelled) return;
          setLiveValidation(valRes);
          setRefCatalog(refRes);
          const refs = refRes.references || [];
          const keep = refs.find((r) => r.crystal_id === referenceCrystalId);
          if (!keep) {
            setReferenceCrystalId("");
            if (onSelectReference) {
              onSelectReference(refs.length > 0 ? refs[0] : null);
            }
          } else if (onSelectReference) {
            onSelectReference(keep);
          }
        })
        .catch(() => {})
        .finally(() => {
          if (!cancelled) setLoadingLookup(false);
        });
    }, 200);

    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [elementsQuery]);

  const handleReferenceChange = (cid) => {
    setReferenceCrystalId(cid);
    const refs = refCatalog.references || [];
    const chosen = cid ? refs.find((r) => r.crystal_id === cid) : refs[0];
    if (onSelectReference) {
      onSelectReference(chosen || null);
    }
  };

  const activeSelectedRef = useMemo(() => {
    const refs = refCatalog.references || [];
    if (referenceCrystalId) {
      return refs.find((r) => r.crystal_id === referenceCrystalId) || null;
    }
    return refs[0] || null;
  }, [refCatalog.references, referenceCrystalId]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (running || submitting) return;
    setValidationError("");

    const q = elementsQuery.trim();
    if (!q) {
      setValidationError("Enter a chemical element, element list, or chemical formula.");
      return;
    }

    const popNum = Number(populationSize);
    if (!Number.isInteger(popNum) || popNum < 3 || popNum > 60) {
      setValidationError("Population Size must be an integer between 3 and 60.");
      return;
    }
    const genNum = Number(generations);
    if (!Number.isInteger(genNum) || genNum < 1 || genNum > 40) {
      setValidationError("Generations must be an integer between 1 and 40.");
      return;
    }
    const mutNum = Number(mutationStrength);
    if (Number.isNaN(mutNum) || mutNum < 0.1 || mutNum > 3.0) {
      setValidationError("Initial Mutation Strength must be between 0.1 and 3.0.");
      return;
    }

    setSubmitting(true);
    try {
      const check = await api.validateInput({ elements_query: q });
      setLiveValidation(check);
      if (!check.valid) {
        setValidationError((check.errors || []).join("; "));
        return;
      }
      if (check.generation_support && !check.generation_support.supported) {
        setValidationError(
          check.generation_support.limitation ||
            "Requested composition cannot be constructed as a bounded periodic crystal."
        );
        return;
      }

      const payload = {
        elements_query: q,
        dataset_name: "auto",
        reference_crystal_id: referenceCrystalId || null,
        reference_material_id: activeSelectedRef?.material_id || null,
        population_size: popNum,
        generations: genNum,
        initial_mutation_strength: mutNum,
        adaptive_mutation: adaptiveMutation,
        relax_candidates: true,
        max_candidates: Math.min(500, Math.max(popNum * (genNum + 1), popNum + 4)),
        preserve_composition: Boolean(check.parsed_formula),
      };

      await onStartDiscovery(payload);
    } catch (err) {
      setValidationError(err.message || "Input validation failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const parsedEls = liveValidation?.parsed_elements || [];
  const parsedFormula = liveValidation?.parsed_formula || null;
  const warnings = liveValidation?.warnings || [];

  const stoichDisplay = parsedFormula?.stoichiometric_ratios
    ? `${parsedFormula.reduced_formula} (${Object.entries(parsedFormula.stoichiometric_ratios)
        .map(([el, amt]) => `${el}=${amt}`)
        .join(", ")})`
    : parsedEls.length > 0
    ? "Multi-stoichiometry (no fixed ratio)"
    : "—";

  return (
    <form
      className="glass-card p-4 space-y-3.5 relative overflow-hidden"
      onSubmit={handleSubmit}
    >
      {/* Header */}
      <div className="flex items-center justify-between border-b border-purple-500/20 pb-2.5">
        <div className="flex items-center gap-2">
          <Sparkles className="w-4 h-4 text-purple-400" />
          <h2 className="text-sm font-bold text-white tracking-tight">
            Discovery Parameters
          </h2>
        </div>
        <span className="text-[11px] text-purple-300 font-medium px-2 py-0.5 rounded-full bg-purple-500/10 border border-purple-500/25">
          All 118 Elements
        </span>
      </div>

      {/* 1. Chemical Elements or Formula (Single Source of Truth) */}
      <div>
        <div className="flex items-center justify-between mb-1">
          <label className="block text-xs font-medium text-slate-200">
            Chemical Elements or Formula
          </label>
          {loadingLookup && (
            <span className="text-[10px] text-purple-300 animate-pulse">Parsing &amp; searching…</span>
          )}
        </div>
        <input
          type="text"
          className={`w-full rounded-lg bg-black/60 border px-3 py-2 text-sm text-white focus:outline-none transition ${
            liveValidation && !liveValidation.valid
              ? "border-rose-500/70 focus:border-rose-400"
              : "border-purple-500/30 focus:border-purple-400"
          }`}
          value={elementsQuery}
          onChange={(e) => {
            setElementsQuery(e.target.value);
            setValidationError("");
          }}
          placeholder="e.g. Ca, Li Fe O, CaCl2, LiFePO4, La0.7Sr0.3MnO3, Ca(OH)2"
        />

        {liveValidation && !liveValidation.valid ? (
          <p className="text-[11px] text-rose-300 mt-1">
            {(liveValidation.errors || []).join("; ")}
          </p>
        ) : liveValidation?.valid ? (
          <div className="text-[11px] text-slate-400 mt-1.5 space-y-0.5">
            <div>
              {liveValidation.input_type === "chemical_formula"
                ? "Parsed chemical formula: "
                : liveValidation.input_type === "element"
                ? "Parsed element: "
                : "Parsed elements: "}
              <span className="text-purple-300 font-semibold">
                {parsedEls.join(" · ")}
              </span>
            </div>
            {parsedFormula && (
              <div className="font-mono text-[10px] text-purple-200/90">
                Stoichiometry:{" "}
                {Object.entries(parsedFormula.stoichiometric_ratios || {})
                  .map(([el, amt]) => `${el}=${amt}`)
                  .join(", ")}
                {parsedFormula.integer_formula &&
                parsedFormula.integer_formula !== parsedFormula.input
                  ? ` · Supercell: ${parsedFormula.integer_formula} (${parsedFormula.supercell_atom_count} atoms)`
                  : ""}
              </div>
            )}
          </div>
        ) : null}
      </div>

      {/* 2. Reference Crystal (Auto-searched across MP-20, Perov-5, Carbon-24, MatBench MP Gap) */}
      <div>
        <div className="flex items-center justify-between mb-1">
          <label className="block text-xs font-medium text-slate-200">
            Reference Crystal
          </label>
          {refCatalog.match_category && (
            <span className="text-[10px] px-1.5 py-0.5 rounded bg-purple-500/15 border border-purple-500/25 text-purple-200">
              {refCatalog.match_category}
            </span>
          )}
        </div>
        <select
          className="w-full rounded-lg bg-black/70 border border-purple-500/30 px-2.5 py-2 text-xs text-slate-100 focus:border-purple-400 focus:outline-none"
          value={referenceCrystalId}
          onChange={(e) => handleReferenceChange(e.target.value)}
        >
          <option value="" className="bg-[#090514]">
            {(refCatalog.references || []).length > 0
              ? `Auto-select dataset reference (${refCatalog.references.length} found)`
              : "No dataset reference found."}
          </option>
          {(refCatalog.references || []).map((r) => {
            const dsLabel = DATASET_LABELS[r.dataset_name] || r.dataset_name;
            const tag =
              r.match_type === "exact"
                ? "exact match"
                : r.match_type === "subset"
                ? "subset match"
                : "compatible";
            return (
              <option key={r.crystal_id} value={r.crystal_id} className="bg-[#090514]">
                {r.formula} · {r.material_id} · {dsLabel} · {r.atom_count} atoms ({tag})
              </option>
            );
          })}
        </select>
        {refCatalog.notice && (
          <p
            className={`text-[11px] mt-1.5 leading-snug ${
              refCatalog.match_mode === "exact_composition" ||
              refCatalog.match_mode === "exact_elements"
                ? "text-emerald-300/90"
                : refCatalog.match_mode === "invalid_input"
                ? "text-rose-300"
                : "text-purple-300/95"
            }`}
          >
            {refCatalog.notice}
          </p>
        )}
      </div>

      {/* 3 & 4. Population Size & Generations */}
      <div className="grid grid-cols-2 gap-3">
        <div>
          <label className="block text-xs font-medium text-slate-200 mb-1">
            Population Size
          </label>
          <input
            type="number"
            min={3}
            max={60}
            value={populationSize}
            onChange={(e) => setPopulationSize(e.target.value)}
            className="w-full rounded-lg bg-black/60 border border-purple-500/30 px-3 py-1.5 text-sm text-white focus:border-purple-400 focus:outline-none"
          />
          <span className="text-[10px] text-slate-500">Range: 3–60</span>
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-200 mb-1">
            Generations
          </label>
          <input
            type="number"
            min={1}
            max={40}
            value={generations}
            onChange={(e) => setGenerations(e.target.value)}
            className="w-full rounded-lg bg-black/60 border border-purple-500/30 px-3 py-1.5 text-sm text-white focus:border-purple-400 focus:outline-none"
          />
          <span className="text-[10px] text-slate-500">Range: 1–40</span>
        </div>
      </div>

      {/* 5. Initial Mutation Strength */}
      <div>
        <div className="flex items-center justify-between mb-1">
          <label className="text-xs font-medium text-slate-200">
            Initial Mutation Strength (σ)
          </label>
          <span className="text-xs font-mono font-bold text-purple-300 bg-purple-500/15 border border-purple-500/30 px-2 py-0.5 rounded">
            {Number(mutationStrength).toFixed(2)}
          </span>
        </div>
        <div className="flex items-center gap-2.5">
          <input
            type="range"
            min={0.1}
            max={3.0}
            step={0.05}
            value={mutationStrength}
            onChange={(e) => setMutationStrength(e.target.value)}
            className="flex-1 accent-purple-500 cursor-pointer"
          />
          <input
            type="number"
            min={0.1}
            max={3.0}
            step={0.05}
            value={mutationStrength}
            onChange={(e) => setMutationStrength(e.target.value)}
            className="w-16 rounded-lg bg-black/60 border border-purple-500/30 px-2 py-1 text-xs text-white text-center focus:border-purple-400 focus:outline-none"
          />
        </div>
      </div>

      {/* 6. Mutation Strategy */}
      <div className="space-y-1.5">
        <label className="block text-xs font-medium text-slate-200">
          Mutation Strategy
        </label>
        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            onClick={() => setAdaptiveMutation(false)}
            className={`px-3 py-2 rounded-lg text-xs font-semibold border transition text-left ${
              !adaptiveMutation
                ? "bg-purple-600/25 border-purple-400 text-white shadow-glow"
                : "bg-black/50 border-purple-500/25 text-slate-400 hover:text-slate-200"
            }`}
          >
            <div>Fixed Mutation</div>
            <div className="text-[10px] font-normal opacity-80">Constant σ &amp; rate</div>
          </button>
          <button
            type="button"
            onClick={() => setAdaptiveMutation(true)}
            className={`px-3 py-2 rounded-lg text-xs font-semibold border transition text-left ${
              adaptiveMutation
                ? "bg-purple-600/25 border-purple-400 text-white shadow-glow"
                : "bg-black/50 border-purple-500/25 text-slate-400 hover:text-slate-200"
            }`}
          >
            <div className="flex items-center justify-between gap-1">
              <span>Adaptive Diversity</span>
              {adaptiveMutation && <CheckCircle2 className="w-3.5 h-3.5 text-purple-300 shrink-0" />}
            </div>
            <div className="text-[10px] font-normal opacity-80">Diversity-aware ON</div>
          </button>
        </div>
      </div>

      {/* Input Verification Summary (All 9 Required Fields) */}
      <div className="rounded-lg bg-black/45 border border-purple-500/20 p-2.5 text-[11px] text-slate-300 space-y-1">
        <div className="font-semibold text-purple-300 uppercase tracking-wider text-[10px]">
          Input Verification Summary
        </div>
        <div className="grid grid-cols-2 gap-x-2 gap-y-0.5">
          <span>Original input:</span>
          <span className="text-right font-mono text-white truncate" title={elementsQuery.trim()}>
            {elementsQuery.trim() || "—"}
          </span>
          <span>Parsed elements:</span>
          <span className="text-right font-mono text-purple-200">
            {parsedEls.length ? parsedEls.join(" ") : "—"}
          </span>
          <span>Stoichiometry:</span>
          <span className="text-right font-mono text-white truncate" title={stoichDisplay}>
            {stoichDisplay}
          </span>
          <span>Reference crystal:</span>
          <span className="text-right truncate text-white">
            {activeSelectedRef
              ? `${activeSelectedRef.formula} (${activeSelectedRef.material_id}, ${activeSelectedRef.atom_count} at)`
              : "None (De novo synthesis)"}
          </span>
          <span>Reference dataset:</span>
          <span className="text-right text-white">
            {activeSelectedRef
              ? DATASET_LABELS[activeSelectedRef.dataset_name] || activeSelectedRef.dataset_name
              : "None matched"}
          </span>
          <span>Population size:</span>
          <span className="text-right font-mono text-white">{populationSize}</span>
          <span>Generations:</span>
          <span className="text-right font-mono text-white">{generations}</span>
          <span>Mutation strength:</span>
          <span className="text-right font-mono text-white">{Number(mutationStrength).toFixed(2)}</span>
          <span>Mutation strategy:</span>
          <span className="text-right text-purple-200">
            {adaptiveMutation ? "Adaptive Diversity-Aware" : "Fixed Mutation"}
          </span>
        </div>
      </div>

      {warnings.length > 0 && (
        <div className="flex items-start gap-2 rounded-lg bg-amber-500/15 border border-amber-500/35 p-2.5 text-xs text-amber-200">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
          <div className="space-y-1">
            {warnings.map((w, i) => (
              <div key={i}>{w}</div>
            ))}
          </div>
        </div>
      )}

      {validationError && (
        <div className="flex items-start gap-2 rounded-lg bg-rose-500/15 border border-rose-500/40 p-2.5 text-xs text-rose-200">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{validationError}</span>
        </div>
      )}

      {/* 7. Start Discovery */}
      <div className="pt-1 flex items-center gap-2">
        <button
          type="submit"
          disabled={running || submitting}
          className="flex-1 flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-purple-600 via-violet-600 to-fuchsia-600 hover:from-purple-500 hover:to-fuchsia-500 disabled:opacity-50 px-4 py-2.5 text-sm font-bold text-white shadow-lg shadow-purple-700/30 transition cursor-pointer"
        >
          <Play className="w-4 h-4 fill-current" />
          {running
            ? "Running Discovery…"
            : submitting
            ? "Validating…"
            : "Start Discovery"}
        </button>

        {running && (
          <button
            type="button"
            onClick={onStopDiscovery}
            className="flex items-center justify-center gap-1.5 rounded-xl bg-rose-500/20 hover:bg-rose-500/35 border border-rose-500/50 px-3.5 py-2.5 text-xs font-semibold text-rose-200 transition"
          >
            <Square className="w-3.5 h-3.5 fill-current" />
            Stop
          </button>
        )}
      </div>

      {/* Crystal Decoration on Left Sidebar */}
      <div className="pt-2 border-t border-purple-500/15 flex items-center justify-between gap-3 opacity-85">
        <div className="text-[11px] text-slate-400 leading-relaxed">
          <div className="text-purple-300 font-semibold">Lattice Engine Active</div>
          Adaptive Evolution · Pymatgen · CHGNet
        </div>
        <svg
          width="54"
          height="54"
          viewBox="0 0 64 64"
          fill="none"
          aria-hidden="true"
          className="shrink-0 drop-shadow-[0_0_12px_rgba(168,85,247,0.45)]"
        >
          <polygon
            points="32,4 56,18 56,46 32,60 8,46 8,18"
            stroke="#c084fc"
            strokeWidth="1.6"
            fill="rgba(147,51,234,0.12)"
          />
          <polyline points="32,4 32,32 56,46" stroke="#a855f7" strokeWidth="1.2" opacity="0.85" />
          <polyline points="8,46 32,32 56,18" stroke="#e879f9" strokeWidth="1.2" opacity="0.7" />
          <polyline points="8,18 32,32 32,60" stroke="#a855f7" strokeWidth="1.2" opacity="0.7" />
          <circle cx="32" cy="32" r="3.5" fill="#e879f9" />
          <circle cx="32" cy="4" r="2.2" fill="#c084fc" />
          <circle cx="56" cy="18" r="2.2" fill="#c084fc" />
          <circle cx="8" cy="18" r="2.2" fill="#c084fc" />
          <circle cx="56" cy="46" r="2.2" fill="#a855f7" />
          <circle cx="8" cy="46" r="2.2" fill="#a855f7" />
          <circle cx="32" cy="60" r="2.2" fill="#c084fc" />
        </svg>
      </div>
    </form>
  );
}
