import React, { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { AlertTriangle, Download, Eye, Search, Sparkles } from "lucide-react";
import { api } from "../services/api.js";

const CATEGORIES = [
  { id: "all", label: "All Crystals" },
  { id: "mp20", label: "MP-20" },
  { id: "perov_5", label: "Perov-5" },
  { id: "carbon_24", label: "Carbon-24" },
  { id: "matbench_mp_gap", label: "MatBench MP Gap" },
  { id: "generated", label: "Generated Candidates" },
];

function CrystalPreviewImage({ crystalId, formula }) {
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    setFailed(false);
  }, [crystalId]);

  if (failed) {
    return (
      <div className="h-44 w-full rounded-xl bg-[#070410] border border-rose-500/30 flex flex-col items-center justify-center p-3 text-center">
        <AlertTriangle className="w-5 h-5 text-rose-400 mb-1" />
        <span className="text-xs font-semibold text-rose-200">Preview unavailable</span>
        <span className="text-[11px] text-slate-400 mt-0.5">
          Structure preview failed for {crystalId}
        </span>
      </div>
    );
  }

  return (
    <img
      src={api.crystalPreviewUrl(crystalId)}
      alt={`${formula} crystal structure preview`}
      loading="lazy"
      onError={() => setFailed(true)}
      className="h-44 w-full object-cover rounded-xl border border-purple-500/25 bg-[#05030b]"
    />
  );
}

export default function CrystalGallery({ onOpenCrystal }) {
  const [category, setCategory] = useState("all");
  const [search, setSearch] = useState("");
  const [crystals, setCrystals] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError("");
    api
      .listCrystals(category, search, 120)
      .then((res) => {
        if (!cancelled) setCrystals(res.crystals || []);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message || "Failed to load crystal gallery.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [category, search]);

  return (
    <div className="space-y-5">
      {/* Header & Filter Bar */}
      <div className="glass-card p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h1 className="text-lg font-extrabold text-white flex items-center gap-2">
              <Sparkles className="w-5 h-5 text-purple-400" />
              Crystal Gallery
            </h1>
            <p className="text-xs text-slate-400 mt-0.5">
              Real visual previews rendered directly from Pymatgen atomic coordinates &amp; lattice vectors
            </p>
          </div>

          <div className="relative">
            <Search className="w-4 h-4 text-purple-300 absolute left-3 top-2.5" />
            <input
              className="pl-9 pr-3 py-2 rounded-xl bg-[#070412] border border-purple-500/30 text-xs text-slate-100 focus:border-purple-400 focus:outline-none w-60"
              placeholder="Search formula, element, ID..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>
        </div>

        <div className="flex flex-wrap gap-2">
          {CATEGORIES.map((cat) => {
            const active = category === cat.id;
            return (
              <button
                key={cat.id}
                type="button"
                onClick={() => setCategory(cat.id)}
                className={`px-3.5 py-1.5 rounded-full text-xs font-semibold border transition ${
                  active
                    ? "bg-purple-600/30 border-purple-400 text-purple-100 shadow-glow"
                    : "bg-black/40 border-purple-500/20 text-slate-300 hover:border-purple-400/50"
                }`}
              >
                {cat.label}
              </button>
            );
          })}
        </div>
      </div>

      {error && (
        <div className="rounded-xl bg-rose-500/15 border border-rose-500/40 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {loading ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          {Array.from({ length: 8 }).map((_, i) => (
            <div key={i} className="glass-card p-4 h-72 animate-pulse">
              <div className="h-40 rounded-xl bg-purple-950/40 mb-3" />
              <div className="h-4 w-28 bg-purple-900/40 rounded mb-2" />
              <div className="h-3 w-40 bg-purple-900/30 rounded" />
            </div>
          ))}
        </div>
      ) : crystals.length === 0 ? (
        <div className="glass-card p-8 text-center text-sm text-slate-400">
          No crystal structures found in this category.
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          {crystals.map((c, idx) => (
            <motion.div
              key={c.crystal_id}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.2, delay: Math.min(idx * 0.02, 0.3) }}
              whileHover={{ y: -3 }}
              className="glass-card p-3.5 flex flex-col justify-between gap-3"
            >
              <div>
                <CrystalPreviewImage crystalId={c.crystal_id} formula={c.formula} />

                <div className="flex items-start justify-between gap-2 mt-3">
                  <div>
                    <h3 className="text-base font-bold text-white">{c.formula}</h3>
                    <p className="text-[11px] text-purple-300 font-medium">
                      {(c.elements || []).join(" · ")} · {c.atom_count} atoms
                    </p>
                  </div>
                  <span
                    className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border ${
                      c.source_type === "generated"
                        ? "bg-purple-500/20 border-purple-400/40 text-purple-200"
                        : "bg-slate-800/90 border-slate-700 text-slate-300"
                    }`}
                  >
                    {c.source_type === "generated"
                      ? `Gen ${c.generation ?? 0}`
                      : c.source}
                  </span>
                </div>

                <div className="text-[11px] text-slate-400 mt-1.5 truncate font-mono">
                  {c.source_type === "generated"
                    ? `Candidate (${c.operation || "evolution"})`
                    : `${c.source} · ${c.split} · ${c.material_id}`}
                </div>
              </div>

              <div className="flex items-center gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => onOpenCrystal(c.crystal_id)}
                  className="glow-btn flex-1 py-2 px-3 rounded-lg text-xs font-semibold text-white inline-flex items-center justify-center gap-1.5"
                >
                  <Eye className="w-3.5 h-3.5" /> View Details
                </button>
                <a
                  href={api.crystalDownloadCifUrl(c.crystal_id)}
                  download
                  className="py-2 px-2.5 rounded-lg bg-purple-950/70 hover:bg-purple-900/70 border border-purple-500/35 text-purple-200 text-xs font-semibold inline-flex items-center gap-1 transition"
                  title="Download CIF"
                >
                  <Download className="w-3.5 h-3.5" /> CIF
                </a>
              </div>
            </motion.div>
          ))}
        </div>
      )}
    </div>
  );
}
