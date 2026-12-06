import React from "react";
import { Cpu } from "lucide-react";
import ModelComponentsPanel from "../components/ModelComponentsPanel.jsx";

export default function ModelLaboratoryPage({ activeResult, modelsStatus }) {
  return (
    <div className="space-y-5">
      <div className="glass-card p-5">
        <div className="flex items-center gap-2 mb-1">
          <Cpu className="w-5 h-5 text-purple-400" />
          <h1 className="text-lg font-extrabold text-white">Model Laboratory</h1>
        </div>
        <p className="text-xs text-slate-400">
          Inspect live execution status for pretrained CHGNet v0.3.0, Pymatgen crystallographic validation, and the Adaptive Diversity-Aware Mutation engine.
        </p>
      </div>

      <ModelComponentsPanel activeResult={activeResult} modelsStatus={modelsStatus} />

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="glass-card p-5 space-y-2">
          <h3 className="text-sm font-bold text-purple-300">Role of Adaptive Evolutionary Optimization</h3>
          <p className="text-xs text-slate-300 leading-relaxed">
            Applies crystallographic lattice/coordinate mutations, parent crossover, and diversity-aware mutation strength adaptation (σ<sub>t</sub> ∈ [0.25, 2.00]). Every candidate structure is independently verified by Pymatgen before CHGNet screening.
          </p>
        </div>
        <div className="glass-card p-5 space-y-2">
          <h3 className="text-sm font-bold text-purple-300">Role of CHGNet (Pretrained v0.3.0)</h3>
          <p className="text-xs text-slate-300 leading-relaxed">
            Checks element compatibility (Z ∈ [1, 94]), predicts potential energy per atom and atomic forces with fingerprint caching, and performs geometry relaxation via <code>StructOptimizer</code>. Raw ML potential energy is kept strictly separate from DFT and <code>E_above_hull</code>.
          </p>
        </div>
      </div>
    </div>
  );
}
