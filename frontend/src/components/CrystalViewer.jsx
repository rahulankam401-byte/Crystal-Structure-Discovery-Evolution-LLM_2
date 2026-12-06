import React, { useEffect, useRef, useState } from "react";
import {
  Box,
  Download,
  FileCode2,
  Layers,
  Maximize,
  Minimize,
  Pause,
  Play,
  RotateCcw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import * as $3Dmol from "3dmol";

export function downloadTextFile(content, filename) {
  if (!content) return;
  const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export default function CrystalViewer({
  candidate,
  height = 360,
  autoSpin = false,
  compact = false,
}) {
  const cardRef = useRef(null);
  const containerRef = useRef(null);
  const viewerRef = useRef(null);
  const [styleMode, setStyleMode] = useState("ball_stick"); // ball_stick | space_fill
  const [supercell, setSupercell] = useState(false);
  const [spinning, setSpinning] = useState(autoSpin);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [textMode, setTextMode] = useState("none"); // none | cif | poscar

  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
      if (viewerRef.current) {
        try {
          viewerRef.current.resize();
          viewerRef.current.render();
        } catch {
          // ignore
        }
      }
    };
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

  useEffect(() => {
    setSpinning(autoSpin);
  }, [autoSpin]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    el.innerHTML = "";

    if (!candidate?.cif) {
      viewerRef.current = null;
      return;
    }

    try {
      const viewer = $3Dmol.createViewer(el, {
        backgroundColor: "#06030e",
      });
      viewerRef.current = viewer;

      const model = viewer.addModel(candidate.cif, "cif");
      if (supercell && typeof model.replicateUnitCell === "function") {
        model.replicateUnitCell(2, 2, 2);
      }

      if (styleMode === "space_fill") {
        viewer.setStyle({}, { sphere: { scale: 0.78, colorscheme: "Jmol" } });
      } else {
        viewer.setStyle(
          {},
          {
            stick: { radius: 0.14, colorscheme: "Jmol" },
            sphere: { scale: 0.34, colorscheme: "Jmol" },
          }
        );
      }

      viewer.addUnitCell(model, {
        box: { color: "#c084fc", linewidth: 1.5 },
      });
      viewer.zoomTo();
      if (spinning && typeof viewer.spin === "function") {
        viewer.spin("y", 0.55);
      }
      viewer.render();
    } catch (err) {
      console.error("3Dmol render error:", err);
    }

    return () => {
      if (viewerRef.current) {
        try {
          if (typeof viewerRef.current.spin === "function") {
            viewerRef.current.spin(false);
          }
          if (typeof viewerRef.current.clear === "function") {
            viewerRef.current.clear();
          }
        } catch {
          // ignore cleanup errors
        }
      }
    };
  }, [candidate, styleMode, supercell, spinning]);

  const handleResetView = () => {
    if (viewerRef.current) {
      viewerRef.current.zoomTo();
      viewerRef.current.render();
    }
  };

  const handleZoom = (factor) => {
    if (viewerRef.current) {
      viewerRef.current.zoom(factor);
      viewerRef.current.render();
    }
  };

  const handleToggleFullscreen = async () => {
    try {
      if (!document.fullscreenElement && cardRef.current?.requestFullscreen) {
        await cardRef.current.requestFullscreen();
      } else if (document.fullscreenElement && document.exitFullscreen) {
        await document.exitFullscreen();
      }
    } catch {
      // ignore if fullscreen is disallowed by browser context
    }
  };

  const lattice = candidate?.lattice || candidate?.lattice_parameters;
  const formula = candidate?.formula || "No Structure Selected";
  const atomCount = candidate?.atom_count ?? candidate?.num_sites;
  const fileStem = candidate
    ? `${candidate.formula || "crystal"}_${candidate.candidate_id || candidate.material_id || "struct"}`
    : "crystal";

  return (
    <div ref={cardRef} className="glass-card p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div className="flex items-center gap-2">
          <Box className="w-4 h-4 text-purple-400" />
          <h3 className="text-sm font-semibold text-slate-100">
            3D Crystal Viewer — <span className="text-purple-300">{formula}</span>
            {candidate?.spacegroup_symbol ? (
              <span className="text-xs text-slate-400 ml-1.5">
                ({candidate.spacegroup_symbol})
              </span>
            ) : null}
          </h3>
        </div>

        {candidate?.cif && (
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() =>
                setStyleMode((m) => (m === "ball_stick" ? "space_fill" : "ball_stick"))
              }
              className="px-2.5 py-1 rounded-md text-xs font-medium bg-black/50 hover:bg-purple-950/60 border border-purple-500/30 text-slate-200 transition"
            >
              {styleMode === "ball_stick" ? "Space-Filling" : "Ball & Stick"}
            </button>
            <button
              type="button"
              onClick={() => setSupercell((v) => !v)}
              className="px-2.5 py-1 rounded-md text-xs font-medium bg-black/50 hover:bg-purple-950/60 border border-purple-500/30 text-slate-200 transition flex items-center gap-1"
              title="Toggle 2x2x2 supercell"
            >
              <Layers className="w-3 h-3" />
              {supercell ? "1×1×1" : "2×2×2"}
            </button>
            <button
              type="button"
              onClick={() => setSpinning((s) => !s)}
              className="px-2 py-1 rounded-md text-xs font-medium bg-black/50 hover:bg-purple-950/60 border border-purple-500/30 text-slate-200 transition flex items-center gap-1"
              title={spinning ? "Pause rotation" : "Rotate 3D crystal"}
            >
              {spinning ? <Pause className="w-3 h-3 text-purple-400" /> : <Play className="w-3 h-3" />}
            </button>
            <button
              type="button"
              onClick={() => handleZoom(1.22)}
              className="px-2 py-1 rounded-md text-xs font-medium bg-black/50 hover:bg-purple-950/60 border border-purple-500/30 text-slate-200 transition"
              title="Zoom in"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => handleZoom(0.82)}
              className="px-2 py-1 rounded-md text-xs font-medium bg-black/50 hover:bg-purple-950/60 border border-purple-500/30 text-slate-200 transition"
              title="Zoom out"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={handleResetView}
              className="px-2 py-1 rounded-md text-xs font-medium bg-black/50 hover:bg-purple-950/60 border border-purple-500/30 text-slate-200 transition"
              title="Reset view"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={handleToggleFullscreen}
              className="px-2 py-1 rounded-md text-xs font-medium bg-black/50 hover:bg-purple-950/60 border border-purple-500/30 text-slate-200 transition"
              title={isFullscreen ? "Exit fullscreen" : "Fullscreen"}
            >
              {isFullscreen ? <Minimize className="w-3.5 h-3.5" /> : <Maximize className="w-3.5 h-3.5" />}
            </button>
            {!compact && (
              <>
                <button
                  type="button"
                  onClick={() => setTextMode((m) => (m === "cif" ? "none" : "cif"))}
                  className="px-2.5 py-1 rounded-md text-xs font-medium bg-black/50 hover:bg-purple-950/60 border border-purple-500/30 text-slate-200 transition flex items-center gap-1"
                >
                  <FileCode2 className="w-3 h-3" />
                  CIF
                </button>
                {candidate.poscar && (
                  <button
                    type="button"
                    onClick={() => setTextMode((m) => (m === "poscar" ? "none" : "poscar"))}
                    className="px-2.5 py-1 rounded-md text-xs font-medium bg-black/50 hover:bg-purple-950/60 border border-purple-500/30 text-slate-200 transition flex items-center gap-1"
                  >
                    <FileCode2 className="w-3 h-3" />
                    POSCAR
                  </button>
                )}
              </>
            )}
            <button
              type="button"
              onClick={() => downloadTextFile(candidate.cif, `${fileStem}.cif`)}
              className="px-2.5 py-1 rounded-md text-xs font-medium bg-purple-500/20 hover:bg-purple-500/35 border border-purple-400/50 text-purple-200 transition flex items-center gap-1"
            >
              <Download className="w-3 h-3" />
              Download CIF
            </button>
            {candidate.poscar && (
              <button
                type="button"
                onClick={() => downloadTextFile(candidate.poscar, `${fileStem}.vasp`)}
                className="px-2.5 py-1 rounded-md text-xs font-medium bg-fuchsia-500/15 hover:bg-fuchsia-500/30 border border-fuchsia-400/40 text-fuchsia-200 transition flex items-center gap-1"
              >
                <Download className="w-3 h-3" />
                Download POSCAR
              </button>
            )}
          </div>
        )}
      </div>

      {candidate?.cif ? (
        <div
          ref={containerRef}
          className="dmol-host"
          style={{ height: isFullscreen ? "72vh" : `${height}px` }}
        />
      ) : (
        <div
          className="dmol-host flex items-center justify-center p-6 text-center text-sm text-slate-400"
          style={{ height: `${height}px` }}
        >
          Select a compatible reference crystal or run discovery to inspect the real 3D unit cell, bonds, and atomic coordinates.
        </div>
      )}

      {candidate && (
        <div className="mt-3 space-y-2">
          <div className="flex flex-wrap gap-2 text-xs">
            <span className="px-2.5 py-1 rounded-full bg-black/60 border border-purple-500/25 text-slate-200">
              Formula: <strong className="text-purple-300">{candidate.formula}</strong>
            </span>
            {candidate.elements && (
              <span className="px-2.5 py-1 rounded-full bg-black/60 border border-purple-500/25 text-slate-200">
                Elements: <strong>{candidate.elements.join(" · ")}</strong>
              </span>
            )}
            {atomCount !== undefined && (
              <span className="px-2.5 py-1 rounded-full bg-black/60 border border-purple-500/25 text-slate-200">
                Atoms: <strong>{atomCount}</strong>
              </span>
            )}
            {lattice && (
              <>
                <span className="px-2.5 py-1 rounded-full bg-black/60 border border-purple-500/25 text-slate-300">
                  Lattice: a={lattice.a.toFixed(2)} Å, b={lattice.b.toFixed(2)} Å, c={lattice.c.toFixed(2)} Å
                </span>
                <span className="px-2.5 py-1 rounded-full bg-black/60 border border-purple-500/25 text-slate-300">
                  Angles: α={lattice.alpha.toFixed(1)}°, β={lattice.beta.toFixed(1)}°, γ={lattice.gamma.toFixed(1)}°
                </span>
              </>
            )}
            {candidate.volume !== undefined && (
              <span className="px-2.5 py-1 rounded-full bg-black/60 border border-purple-500/25 text-slate-300">
                V={Number(candidate.volume).toFixed(2)} Å³
              </span>
            )}
          </div>

          {!compact && candidate.rationale && (
            <p className="text-xs text-slate-400 leading-relaxed">
              <span className="text-slate-200 font-medium">
                Selected Candidate ({candidate.candidate_id || candidate.material_id}) — {candidate.operation || candidate.origin || "reference"}:
              </span>{" "}
              {candidate.rationale}
            </p>
          )}

          {textMode === "cif" && candidate.cif && (
            <pre className="p-3 rounded-lg bg-[#050914] border border-slate-800 text-[11px] text-slate-300 overflow-auto max-h-44 font-mono">
              {candidate.cif}
            </pre>
          )}
          {textMode === "poscar" && candidate.poscar && (
            <pre className="p-3 rounded-lg bg-[#050914] border border-slate-800 text-[11px] text-slate-300 overflow-auto max-h-44 font-mono">
              {candidate.poscar}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}
