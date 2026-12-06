import React from "react";
import ResultsCharts from "../components/ResultsCharts.jsx";

export default function EvolutionHistory({ result }) {
  const history = result?.history || [];

  return (
    <div>
      {history.length === 0 ? (
        <div className="card">
          <p style={{ margin: 0, color: "#94a3b8" }}>
            No evolution history loaded yet. Start a discovery run or select a saved run in Candidate Results.
          </p>
        </div>
      ) : (
        <>
          <ResultsCharts history={history} />
          <div className="card">
            <h3 className="card-title">
              <span>Generation-Wise Evolution Log ({result.target_formula})</span>
            </h3>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Gen</th>
                    <th>Pop</th>
                    <th>Valid Rate</th>
                    <th>Relax Conv.</th>
                    <th>Diversity</th>
                    <th>Mut. Strength σ</th>
                    <th>Mut. Rate</th>
                    <th>Regime</th>
                    <th>Best Fitness</th>
                    <th>Mean Fitness</th>
                    <th>Min E/atom</th>
                    <th>Unique Total</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((row) => (
                    <tr key={row.generation}>
                      <td><strong>G{row.generation}</strong></td>
                      <td>{row.population_size}</td>
                      <td>{(row.valid_rate * 100).toFixed(0)}%</td>
                      <td>{((row.relaxation_success_rate ?? 0) * 100).toFixed(0)}%</td>
                      <td>{row.diversity_score.toFixed(4)}</td>
                      <td><strong>{row.mutation_strength?.toFixed(3) ?? "—"}</strong></td>
                      <td>{row.mutation_rate.toFixed(3)}</td>
                      <td><span className="badge badge-neutral">{row.adaptive_regime || "—"}</span></td>
                      <td>{row.best_fitness.toFixed(4)}</td>
                      <td>{row.mean_fitness.toFixed(4)}</td>
                      <td>{row.min_energy_per_atom !== null && row.min_energy_per_atom !== undefined ? row.min_energy_per_atom.toFixed(4) : "—"}</td>
                      <td>{row.unique_candidates_total ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
