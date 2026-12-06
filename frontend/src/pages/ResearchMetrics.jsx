import React from "react";
import ModelComponentsPanel from "../components/ModelComponentsPanel.jsx";

export default function ResearchMetrics({ activeResult, recentRuns, modelsStatus }) {
  return (
    <div>
      <ModelComponentsPanel activeResult={activeResult} modelsStatus={modelsStatus} />

      <div className="two-col">
        <div className="card">
          <h3 className="card-title">Primary Contribution: Adaptive Diversity-Aware Mutation</h3>
          <p style={{ fontSize: "0.84rem", color: "#cbd5e1" }}>
            Mutation strength &sigma;<sub>t</sub> &isin; [0.25, 2.00] updates dynamically at each generation t from population validity rate v<sub>t</sub> &isin; [0, 1] and structural diversity d<sub>t</sub> &isin; [0, 1], with bounded single-step changes |&Delta;&sigma;| &le; 0.25:
          </p>
          <ul style={{ fontSize: "0.82rem", color: "#94a3b8", paddingLeft: "1.2rem" }}>
            <li><strong>Low validity</strong> (v<sub>t</sub> &lt; 0.65): dampen perturbation &sigma;<sub>t+1</sub> = &sigma;<sub>t</sub> &middot; (1 &minus; 0.65(0.65 &minus; v<sub>t</sub>)).</li>
            <li><strong>High validity &amp; low diversity</strong> (v<sub>t</sub> &ge; 0.85, d<sub>t</sub> &lt; 0.25): boost exploration &sigma;<sub>t+1</sub> = &sigma;<sub>t</sub> + 0.90(0.25 &minus; d<sub>t</sub>) + 0.10.</li>
            <li><strong>Good validity &amp; diversity</strong> (v<sub>t</sub> &ge; 0.65, d<sub>t</sub> &ge; 0.40): moderately refine &sigma;<sub>t+1</sub> = 0.92 &sigma;<sub>t</sub>.</li>
          </ul>
        </div>

        <div className="card">
          <h3 className="card-title">Normalized Multi-Objective Fitness &amp; Scientific Honesty</h3>
          <p style={{ fontSize: "0.84rem", color: "#cbd5e1" }}>
            All fitness sub-terms are normalized into [0, 1] before weighted combination—quantities with incompatible physical units are never summed raw:
          </p>
          <ul style={{ fontSize: "0.82rem", color: "#94a3b8", paddingLeft: "1.2rem" }}>
            <li><strong>Energy score</strong>: 1 / (1 + exp(0.45(E/atom + 4.5)))</li>
            <li><strong>Force score</strong>: exp(&minus;F<sub>max</sub> / 1.0)</li>
            <li><strong>Novelty &amp; Symmetry</strong>: pairwise descriptor distance &amp; spacegroup index in [0, 1]</li>
            <li><strong>E<sub>above_hull</sub></strong>: computed only when a complete compatible PhaseDiagram exists; otherwise reported strictly as <code>unavailable</code>. Screening energies are never labeled as DFT or E<sub>hull</sub>.</li>
          </ul>
        </div>
      </div>

      {activeResult?.metrics && (
        <div className="card">
          <h3 className="card-title">Active Run Research Summary ({activeResult.run_id})</h3>
          <div className="metrics-grid">
            <div className="metric-tile">
              <div className="metric-label">Evaluated</div>
              <div className="metric-value">{activeResult.total_candidates_evaluated}</div>
            </div>
            <div className="metric-tile">
              <div className="metric-label">Cache Hits</div>
              <div className="metric-value">{activeResult.cache_hits}</div>
            </div>
            <div className="metric-tile">
              <div className="metric-label">Unique Rate</div>
              <div className="metric-value">{(activeResult.metrics.uniqueness_rate * 100).toFixed(0)}%</div>
            </div>
            <div className="metric-tile">
              <div className="metric-label">Mean Novelty</div>
              <div className="metric-value">{activeResult.metrics.mean_novelty.toFixed(3)}</div>
            </div>
          </div>
        </div>
      )}

      {recentRuns && recentRuns.length > 0 && (
        <div className="card">
          <h3 className="card-title">Recorded Runs Ledger</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Run ID</th>
                  <th>Target</th>
                  <th>Dataset</th>
                  <th>Mode</th>
                  <th>LLM</th>
                  <th>CHGNet</th>
                  <th>Best Fitness</th>
                  <th>Validity</th>
                  <th>Diversity</th>
                  <th>Runtime</th>
                </tr>
              </thead>
              <tbody>
                {recentRuns.map((r) => (
                  <tr key={r.run_id}>
                    <td>{r.run_id}</td>
                    <td><strong>{r.target_formula}</strong></td>
                    <td>{r.dataset_name}</td>
                    <td>{r.adaptive_mutation ? "Adaptive" : "Fixed"}</td>
                    <td>{r.llm_provider_used || "—"}</td>
                    <td>{r.backend_used || "—"}</td>
                    <td>{r.metrics?.best_fitness?.toFixed(4) ?? "—"}</td>
                    <td>{r.metrics?.valid_rate !== undefined ? `${(r.metrics.valid_rate * 100).toFixed(0)}%` : "—"}</td>
                    <td>{r.metrics?.diversity?.toFixed(3) ?? "—"}</td>
                    <td>{r.runtime_seconds !== undefined ? `${r.runtime_seconds.toFixed(2)}s` : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
