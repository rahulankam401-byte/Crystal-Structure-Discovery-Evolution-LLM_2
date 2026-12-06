import React, { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AlertCircle, Atom, Download, Layers, X } from "lucide-react";
import { api } from "../services/api.js";
import CrystalViewer, { downloadTextFile } from "./CrystalViewer.jsx";

export default function CrystalDetailModal({ crystalId, fallbackCandidate, onClose }) {
  const [detail, setDetail] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!crystalId && !fallbackCandidate) {
      setDetail(null);
      return;
    }

    if (!crystalId) {
      setDetail(fallbackCandidate);
      setError("");
      return;
    }

    let cancelled = false;
    setLoading(true);
    setError("");
    setDetail(null);

    api
      .getCrystalDetail(crystalId)
      .then((res) => {
        if (!cancelled) setDetail(res);
      })
      .catch((err) => {
        if (!cancelled) {
          if (fallbackCandidate && fallbackCandidate.cif) {
            setDetail(fallbackCandidate);
          } else {
            setError(err.message || `Could not load crystal '${crystalId}'.`);
          }
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [crystalId, fallbackCandidate]);

  if (!crystalId && !fallbackCandidate) return null;

  const props = detail?.properties || {
    formation_energy_per_atom: detail?.formation_energy_per_atom,
    e_above_hull: detail?.e_above_hull,
    e_hull_status: detail?.e_hull_status,
    band_gap: detail?.band_gap,
    energy_per_atom: detail?.energy_per_atom,
    fitness: detail?.fitness,
  };

  const cifHref = crystalId ? api.crystalDownloadCifUrl(crystalId) : null;
  const poscarHref = crystalId ? api.crystalDownloadPoscarUrl(crystalId) : null;

  return (
    <AnimatePresence>
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        exit={{ opacity: 0 }}
        className="fixed inset-0 z-50 bg-black/80 backdrop-blur-md flex items-center justify-center p-4 overflow-y-auto"
        onClick={onClose}
      >
        <motion.div
          initial={{ opacity: 0, scale: 0.96, y: 12 }}
          animate={{ opacity: 1, scale: 1, y: 0 }}
          exit={{ opacity: 0, scale: 0.96, y: 12 }}
          transition={{ duration: 0.2 }}
          className="glass-card w-full max-w-5xl max-h-[92vh] overflow-y-auto p-5 sm:p-6 border-purple-500/40"
          onClick={(e) => e.stopPropagation()}
        >
          {/* Header */}
          <div className="flex items-start justify-between gap-3 border-b border-purple-500/20 pb-3 mb-4">
            <div>
              <div className="flex items-center gap-2">
                <Atom className="w-5 h-5 text-purple-400" />
                <h2 className="text-lg font-extrabold text-white">
                  {detail ? `${detail.formula} — Crystal Details` : `Crystal Inspector`}
                </h2>
                {detail?.source_type && (
                  <span
                    className={`px-2.5 py-0.5 rounded-full text-[11px] font-semibold ${
                      detail.source_type === "generated"
                        ? "bg-purple-500/20 text-purple-200 border border-purple-500/40"
                        : "bg-emerald-500/15 text-emerald-300 border border-emerald-500/35"
                    }`}
                  >
                    {detail.source_type === "generated" ? "Generated Candidate" : "Reference Crystal"}
                  </span>
                )}
              </div>
              <p className="text-xs text-slate-400 mt-1 font-mono">
                ID: {crystalId || detail?.candidate_id}
                {detail?.source ? ` · Source: ${detail.source}` : ""}
                {detail?.split ? ` (${detail.split})` : ""}
                {detail?.generation !== null && detail?.generation !== undefined
                  ? ` · Generation G${detail.generation}`
                  : ""}
              </p>
            </div>

            <button
              type="button"
              onClick={onClose}
              className="p-2 rounded-lg bg-purple-950/60 hover:bg-purple-900/60 border border-purple-500/30 text-slate-200 transition"
              aria-label="Close crystal detail modal"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          {loading && (
            <div className="py-12 text-center space-y-3">
              <div className="w-8 h-8 mx-auto rounded-full border-2 border-purple-400 border-t-transparent animate-spin" />
              <p className="text-sm text-purple-200">Loading exact structure from backend...</p>
            </div>
          )}

          {error && !loading && (
            <div className="flex items-start gap-2.5 rounded-xl bg-rose-500/15 border border-rose-500/40 p-4 text-sm text-rose-200">
              <AlertCircle className="w-5 h-5 shrink-0 mt-0.5" />
              <div>
                <div className="font-semibold">Failed to load crystal structure</div>
                <div className="text-xs text-rose-300 mt-0.5">{error}</div>
              </div>
            </div>
          )}

          {detail && !loading && (
            <div className="space-y-4">
              {/* Interactive 3D Viewer */}
              <CrystalViewer candidate={detail} height={360} />

              {/* Download Controls */}
              <div className="flex flex-wrap items-center justify-between gap-3 glass-tile p-3">
                <div className="flex flex-wrap gap-2 text-xs">
                  <span className="px-2.5 py-1 rounded bg-purple-950/60 border border-purple-500/25">
                    Formula: <strong className="text-purple-200">{detail.formula}</strong>
                  </span>
                  <span className="px-2.5 py-1 rounded bg-purple-950/60 border border-purple-500/25">
                    Elements: <strong>{(detail.elements || []).join(", ")}</strong>
                  </span>
                  <span className="px-2.5 py-1 rounded bg-purple-950/60 border border-purple-500/25">
                    Atoms: <strong>{detail.atom_count || detail.num_sites}</strong>
                  </span>
                  <span className="px-2.5 py-1 rounded bg-purple-950/60 border border-purple-500/25">
                    Spacegroup: <strong>{detail.spacegroup_symbol || "P1"} (#{detail.spacegroup_number || 1})</strong>
                  </span>
                </div>

                <div className="flex items-center gap-2">
                  {cifHref ? (
                    <a
                      href={cifHref}
                      download
                      className="px-3 py-1.5 rounded-lg bg-purple-600/30 hover:bg-purple-600/45 border border-purple-400/50 text-purple-100 text-xs font-semibold inline-flex items-center gap-1.5 transition"
                    >
                      <Download className="w-3.5 h-3.5" /> Download CIF
                    </a>
                  ) : (
                    <button
                      type="button"
                      onClick={() => downloadTextFile(detail.cif, `${detail.formula}.cif`)}
                      className="px-3 py-1.5 rounded-lg bg-purple-600/30 hover:bg-purple-600/45 border border-purple-400/50 text-purple-100 text-xs font-semibold inline-flex items-center gap-1.5 transition"
                    >
                      <Download className="w-3.5 h-3.5" /> Download CIF
                    </button>
                  )}

                  {poscarHref ? (
                    <a
                      href={poscarHref}
                      download
                      className="px-3 py-1.5 rounded-lg bg-fuchsia-600/25 hover:bg-fuchsia-600/40 border border-fuchsia-400/45 text-fuchsia-100 text-xs font-semibold inline-flex items-center gap-1.5 transition"
                    >
                      <Download className="w-3.5 h-3.5" /> Download POSCAR
                    </a>
                  ) : (
                    detail.poscar && (
                      <button
                        type="button"
                        onClick={() => downloadTextFile(detail.poscar, `${detail.formula}.vasp`)}
                        className="px-3 py-1.5 rounded-lg bg-fuchsia-600/25 hover:bg-fuchsia-600/40 border border-fuchsia-400/45 text-fuchsia-100 text-xs font-semibold inline-flex items-center gap-1.5 transition"
                      >
                        <Download className="w-3.5 h-3.5" /> Download POSCAR
                      </button>
                    )
                  )}
                </div>
              </div>

              {/* Lattice & Properties */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="glass-tile p-4">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-purple-300 mb-2 flex items-center gap-1.5">
                    <Layers className="w-3.5 h-3.5" /> Lattice Parameters
                  </h4>
                  {detail.lattice ? (
                    <div className="grid grid-cols-2 gap-2 text-xs text-slate-300">
                      <div>a = <strong>{detail.lattice.a} Å</strong></div>
                      <div>α = <strong>{detail.lattice.alpha}°</strong></div>
                      <div>b = <strong>{detail.lattice.b} Å</strong></div>
                      <div>β = <strong>{detail.lattice.beta}°</strong></div>
                      <div>c = <strong>{detail.lattice.c} Å</strong></div>
                      <div>γ = <strong>{detail.lattice.gamma}°</strong></div>
                      <div>Volume = <strong>{detail.lattice.volume ?? detail.volume} Å³</strong></div>
                      <div>Density = <strong>{detail.density ?? "—"} g/cm³</strong></div>
                    </div>
                  ) : (
                    <p className="text-xs text-slate-400">Lattice data unavailable</p>
                  )}
                </div>

                <div className="glass-tile p-4">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-purple-300 mb-2">
                    Energy &amp; Property Values
                  </h4>
                  <div className="grid grid-cols-2 gap-2 text-xs text-slate-300">
                    <div>
                      CHGNet Energy:{" "}
                      <strong>
                        {props.energy_per_atom !== null && props.energy_per_atom !== undefined
                          ? `${Number(props.energy_per_atom).toFixed(4)} eV/at`
                          : "N/A"}
                      </strong>
                    </div>
                    <div>
                      Formation Energy:{" "}
                      <strong>
                        {props.formation_energy_per_atom !== null && props.formation_energy_per_atom !== undefined
                          ? `${Number(props.formation_energy_per_atom).toFixed(4)} eV/at`
                          : "N/A"}
                      </strong>
                    </div>
                    <div>
                      E_above_hull:{" "}
                      <strong>
                        {props.e_above_hull !== null && props.e_above_hull !== undefined
                          ? `${Number(props.e_above_hull).toFixed(4)} eV/at`
                          : props.e_hull_status || "unavailable"}
                      </strong>
                    </div>
                    <div>
                      Band Gap (Dataset):{" "}
                      <strong>
                        {props.band_gap !== null && props.band_gap !== undefined
                          ? `${Number(props.band_gap).toFixed(3)} eV`
                          : "N/A"}
                      </strong>
                    </div>
                    {props.fitness !== null && props.fitness !== undefined && (
                      <div>
                        Fitness: <strong className="text-purple-200">{Number(props.fitness).toFixed(4)}</strong>
                      </div>
                    )}
                    {detail.operation && (
                      <div>
                        Operation: <strong className="text-purple-200">{detail.operation}</strong>
                      </div>
                    )}
                  </div>
                </div>
              </div>

              {/* Atomic Coordinates Table */}
              {detail.sites && detail.sites.length > 0 && (
                <div className="glass-tile p-4 overflow-x-auto">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-purple-300 mb-2">
                    Atomic Coordinates ({detail.sites.length} sites)
                  </h4>
                  <table className="w-full text-left border-collapse text-xs">
                    <thead>
                      <tr className="border-b border-purple-500/20 text-[11px] uppercase text-slate-400">
                        <th className="py-1.5 px-2">#</th>
                        <th className="py-1.5 px-2">Species</th>
                        <th className="py-1.5 px-2">Frac X</th>
                        <th className="py-1.5 px-2">Frac Y</th>
                        <th className="py-1.5 px-2">Frac Z</th>
                        <th className="py-1.5 px-2">Cart X (Å)</th>
                        <th className="py-1.5 px-2">Cart Y (Å)</th>
                        <th className="py-1.5 px-2">Cart Z (Å)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {detail.sites.map((site, idx) => (
                        <tr key={idx} className="border-b border-slate-800/60 font-mono">
                          <td className="py-1.5 px-2 text-slate-400">{idx + 1}</td>
                          <td className="py-1.5 px-2 font-sans font-bold text-purple-200">{site.species}</td>
                          <td className="py-1.5 px-2">{site.frac_coords[0].toFixed(4)}</td>
                          <td className="py-1.5 px-2">{site.frac_coords[1].toFixed(4)}</td>
                          <td className="py-1.5 px-2">{site.frac_coords[2].toFixed(4)}</td>
                          <td className="py-1.5 px-2 text-slate-400">{site.coords?.[0]?.toFixed(3) ?? "—"}</td>
                          <td className="py-1.5 px-2 text-slate-400">{site.coords?.[1]?.toFixed(3) ?? "—"}</td>
                          <td className="py-1.5 px-2 text-slate-400">{site.coords?.[2]?.toFixed(3) ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </motion.div>
      </motion.div>
    </AnimatePresence>
  );
}
