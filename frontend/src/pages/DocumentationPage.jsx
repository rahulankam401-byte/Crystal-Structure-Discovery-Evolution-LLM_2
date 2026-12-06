import React from "react";
import { BookOpen } from "lucide-react";

export default function DocumentationPage() {
  return (
    <div className="space-y-4">
      <div className="glass-card p-5">
        <div className="flex items-center gap-2 mb-2">
          <BookOpen className="w-5 h-5 text-purple-400" />
          <h1 className="text-lg font-extrabold text-white">
            CrystalEvolution AI — Documentation
          </h1>
        </div>
        <p className="text-sm text-slate-300 leading-relaxed">
          <strong>Project Overview:</strong> CrystalEvolution AI is an inorganic crystal structure discovery platform integrating evolution-guided Large Language Models, Pymatgen crystallographic validation, pretrained CHGNet potential energy &amp; force screening, and Adaptive Diversity-Aware Mutation.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="glass-card p-5 space-y-2">
          <h3 className="text-sm font-bold text-purple-300">Base Paper &amp; Research Gap</h3>
          <p className="text-xs text-slate-300 leading-relaxed">
            <strong>Base Paper:</strong> <em>MatLLMSearch: Crystal Structure Discovery with Evolution-Guided Large Language Models</em> (arXiv:2502.20933v2), which uses pretrained LLMs (T = 0.95) and pretrained ML potentials in an evolutionary loop.
          </p>
          <p className="text-xs text-slate-400 leading-relaxed">
            <strong>Research Gap:</strong> Fixed mutation rates and perturbation strengths either cause premature diversity collapse (too small) or high geometric invalidity / overlapping atoms (too large).
          </p>
        </div>

        <div className="glass-card p-5 space-y-2">
          <h3 className="text-sm font-bold text-purple-300">Proposed Methodology (Adaptive Diversity-Aware Mutation)</h3>
          <p className="text-xs text-slate-300 leading-relaxed">
            Mutation strength σ<sub>t</sub> ∈ [0.25, 2.00] adjusts dynamically from population validity v<sub>t</sub> and pairwise structural diversity d<sub>t</sub> (|Δσ| ≤ 0.25):
          </p>
          <ul className="text-xs text-slate-400 list-disc pl-5 space-y-1">
            <li>Low validity (v<sub>t</sub> &lt; 0.65) → dampen σ<sub>t+1</sub> = σ<sub>t</sub>(1 − 0.65(0.65 − v<sub>t</sub>))</li>
            <li>High validity &amp; low diversity (v<sub>t</sub> ≥ 0.85, d<sub>t</sub> &lt; 0.25) → boost σ<sub>t+1</sub> = σ<sub>t</sub> + 0.90(0.25 − d<sub>t</sub>) + 0.10</li>
            <li>Good validity &amp; diversity (v<sub>t</sub> ≥ 0.65, d<sub>t</sub> ≥ 0.40) → refine σ<sub>t+1</sub> = 0.92 σ<sub>t</sub></li>
          </ul>
        </div>

        <div className="glass-card p-5 space-y-2">
          <h3 className="text-sm font-bold text-purple-300">Architecture &amp; Scientific Honesty</h3>
          <p className="text-xs text-slate-300 leading-relaxed">
            <strong>Pipeline:</strong> Crystal Datasets → Reference Selection → Initial Population → Pymatgen Periodic Validation → CHGNet v0.3.0 Energy &amp; FIRE Relaxation → Structural Diversity → Normalized [0, 1] Fitness → Selection → Mutation &amp; Crossover → Adaptive Diversity-Aware Mutation.
          </p>
          <p className="text-xs text-slate-400 leading-relaxed">
            Pretrained CHGNet evaluates energies and forces (Z ∈ [1, 94]); raw CHGNet energy is never labeled E_above_hull, and E_above_hull remains <code>unavailable</code> unless valid competing-phase PhaseDiagram energies are supplied.
          </p>
        </div>

        <div className="glass-card p-5 space-y-2">
          <h3 className="text-sm font-bold text-purple-300">Technologies &amp; References</h3>
          <ul className="text-xs text-slate-400 list-disc pl-5 space-y-1">
            <li><strong>Backend:</strong> Python 3.11, FastAPI, Uvicorn, Pymatgen, Spglib, ASE, CHGNet v0.3.0 (PyTorch).</li>
            <li><strong>Frontend:</strong> React 18, Vite 5, Tailwind CSS, Framer Motion, 3Dmol.js, Lucide Icons.</li>
            <li><strong>Datasets:</strong> MP-20, Perov-5, Carbon-24, MatBench MP Gap.</li>
            <li><strong>Reference:</strong> <em>MatLLMSearch</em> (arXiv:2502.20933v2); Deng et al., <em>CHGNet</em> (Nature Machine Intelligence, 2023).</li>
          </ul>
        </div>
      </div>
    </div>
  );
}
