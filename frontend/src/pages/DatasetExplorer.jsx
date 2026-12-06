import React, { useEffect, useRef, useState } from "react";
import { Database, Eye, Layers } from "lucide-react";
import { api } from "../services/api.js";
import CrystalViewer from "../components/CrystalViewer.jsx";

export default function DatasetExplorer({ onSelectStructure, onOpenCrystal }) {
  const [summary, setSummary] = useState(null);
  const [datasetName, setDatasetName] = useState("perov_5");
  const [split, setSplit] = useState("train");
  const [entriesData, setEntriesData] = useState(null);
  const [previewEntry, setPreviewEntry] = useState(null);
  const [error, setError] = useState("");
  const browserRef = useRef(null);

  useEffect(() => {
    api
      .getDatasetsSummary(false)
      .then(setSummary)
      .catch((err) => setError(err.message));
  }, []);

  useEffect(() => {
    const activeSplit = datasetName === "matbench_mp_gap" ? "all" : split;
    api
      .getDatasetEntries(datasetName, activeSplit, 30)
      .then((res) => {
        setEntriesData(res);
        if (res.entries?.length) {
          setPreviewEntry(res.entries[0]);
        }
      })
      .catch((err) => setError(err.message));
  }, [datasetName, split]);

  const activeSplitStats = (summary?.splits || []).filter(
    (s) => s.dataset_name === datasetName
  );

  const handleViewDataset = (ds) => {
    setDatasetName(ds);
    if (ds === "matbench_mp_gap") setSplit("all");
    else if (split === "all") setSplit("train");
    browserRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const handleSelectRow = (row) => {
    setPreviewEntry(row);
    if (onSelectStructure) {
      onSelectStructure({ ...row, candidate_id: row.material_id });
    }
  };

  const handleOpenRowDetail = (row) => {
    const activeSplit = datasetName === "matbench_mp_gap" ? "all" : split;
    const crystalId = `${datasetName}__${activeSplit}__${row.material_id}`;
    if (onOpenCrystal) {
      onOpenCrystal(crystalId, row);
    }
  };

  return (
    <div className="space-y-5">
      {error && (
        <div className="rounded-xl bg-rose-500/15 border border-rose-500/40 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* 4 Dataset Cards */}
      {summary && (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
          {["mp20", "perov_5", "carbon_24", "matbench_mp_gap"].map((ds) => {
            const splits = (summary.splits || []).filter((s) => s.dataset_name === ds);
            const totalRows = splits.reduce((acc, s) => acc + s.total_rows, 0);
            const parsed = splits.reduce((acc, s) => acc + s.parsed_count, 0);
            const missingTotal = splits.reduce(
              (acc, s) =>
                acc +
                Object.values(s.missing_values || {}).reduce((a, b) => a + b, 0),
              0
            );
            const props = [...new Set(splits.flatMap((s) => s.available_properties || []))];
            const elems = [...new Set(splits.flatMap((s) => s.elements_covered || []))].sort();
            const fmt = splits[0]?.structure_format || "CIF";
            const isSelected = datasetName === ds;

            return (
              <div
                key={ds}
                className={`glass-card p-4 flex flex-col justify-between gap-3 ${
                  isSelected ? "border-purple-400/75 shadow-glow" : ""
                }`}
              >
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-sm font-bold text-white uppercase">{ds}</span>
                    <Database className="w-4 h-4 text-purple-400" />
                  </div>
                  <div className="space-y-1 text-xs text-slate-300">
                    <div>
                      Records: <strong>{totalRows}</strong> · Parsed:{" "}
                      <strong className="text-emerald-300">{parsed}</strong> (
                      {totalRows ? ((parsed / totalRows) * 100).toFixed(0) : 0}%)
                    </div>
                    <div>
                      Format: <span className="text-purple-300">{fmt}</span> · Missing: <strong>{missingTotal}</strong>
                    </div>
                    <div className="text-[11px] text-slate-400">
                      Features: {props.length ? props.join(", ") : "None"}
                    </div>
                    <div className="text-[11px] text-slate-400 pt-1">
                      Elements ({elems.length}): <span className="text-slate-200">{elems.join(", ")}</span>
                    </div>
                  </div>
                </div>

                <button
                  type="button"
                  onClick={() => handleViewDataset(ds)}
                  className="glow-btn w-full py-2 px-3 rounded-lg text-xs font-semibold text-white inline-flex items-center justify-center gap-1.5"
                >
                  <Eye className="w-3.5 h-3.5" /> View Dataset
                </button>
              </div>
            );
          })}
        </div>
      )}

      {/* Split Browser Table & 3D Preview */}
      <div ref={browserRef} className="glass-card p-4">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div className="flex items-center gap-2">
            <Layers className="w-4 h-4 text-purple-400" />
            <h2 className="text-sm font-bold text-slate-100">
              Dataset Explorer — <span className="text-purple-300 uppercase">{datasetName}</span>
            </h2>
          </div>
          <div className="flex items-center gap-2">
            <select
              className="rounded-lg bg-[#070412] border border-purple-500/30 px-3 py-1.5 text-xs text-slate-100"
              value={datasetName}
              onChange={(e) => setDatasetName(e.target.value)}
            >
              <option value="perov_5">Perov-5</option>
              <option value="mp20">MP-20</option>
              <option value="carbon_24">Carbon-24</option>
              <option value="matbench_mp_gap">MatBench MP Gap</option>
            </select>
            {datasetName !== "matbench_mp_gap" && (
              <select
                className="rounded-lg bg-[#070412] border border-purple-500/30 px-3 py-1.5 text-xs text-slate-100"
                value={split}
                onChange={(e) => setSplit(e.target.value)}
              >
                <option value="train">train</option>
                <option value="val">val</option>
                <option value="test">test</option>
              </select>
            )}
          </div>
        </div>

        {activeSplitStats.length > 0 && (
          <div className="mb-4 rounded-lg bg-purple-500/10 border border-purple-500/25 px-3 py-2 text-xs text-purple-200">
            Splits: {activeSplitStats.map((s) => `${s.split} (${s.parsed_count}/${s.total_rows})`).join(" · ")}
            {entriesData?.stats && (
              <span className="ml-2 text-slate-300">
                | Duplicates (Struct/Comp): {entriesData.stats.duplicate_structures}/
                {entriesData.stats.duplicate_compositions}
              </span>
            )}
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
          <div className="lg:col-span-7 overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-purple-500/20 text-[11px] uppercase text-slate-400">
                  <th className="py-2 px-2">ID</th>
                  <th className="py-2 px-2">Formula</th>
                  <th className="py-2 px-2">Atoms</th>
                  <th className="py-2 px-2">SG</th>
                  <th className="py-2 px-2">E_form</th>
                  <th className="py-2 px-2">E_hull</th>
                  <th className="py-2 px-2">Band Gap</th>
                  <th className="py-2 px-2">Inspect</th>
                </tr>
              </thead>
              <tbody>
                {(entriesData?.entries || []).map((row) => (
                  <tr
                    key={row.material_id}
                    onClick={() => handleSelectRow(row)}
                    className={`border-b border-slate-800/70 cursor-pointer transition ${
                      previewEntry?.material_id === row.material_id
                        ? "bg-purple-500/15"
                        : "hover:bg-purple-950/30"
                    }`}
                  >
                    <td className="py-2 px-2 font-mono text-slate-300">{row.material_id}</td>
                    <td className="py-2 px-2 font-semibold text-purple-200">{row.formula}</td>
                    <td className="py-2 px-2">{row.atom_count}</td>
                    <td className="py-2 px-2">{row.spacegroup_number ?? "—"}</td>
                    <td className="py-2 px-2">
                      {row.formation_energy_per_atom !== null && row.formation_energy_per_atom !== undefined
                        ? row.formation_energy_per_atom.toFixed(3)
                        : "N/A"}
                    </td>
                    <td className="py-2 px-2">
                      {row.e_above_hull !== null && row.e_above_hull !== undefined
                        ? row.e_above_hull.toFixed(3)
                        : "N/A"}
                    </td>
                    <td className="py-2 px-2">
                      {row.band_gap !== null && row.band_gap !== undefined
                        ? row.band_gap.toFixed(3)
                        : "N/A"}
                    </td>
                    <td className="py-2 px-2" onClick={(e) => e.stopPropagation()}>
                      <button
                        type="button"
                        onClick={() => handleOpenRowDetail(row)}
                        className="px-2 py-1 rounded bg-purple-500/20 hover:bg-purple-500/35 border border-purple-400/50 text-purple-200 text-[11px] inline-flex items-center gap-1"
                      >
                        <Eye className="w-3 h-3" /> View
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="lg:col-span-5">
            <CrystalViewer candidate={previewEntry} height={330} />
          </div>
        </div>
      </div>
    </div>
  );
}
