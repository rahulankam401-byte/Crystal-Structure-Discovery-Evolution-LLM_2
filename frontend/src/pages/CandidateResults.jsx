import React from "react";
import CandidateList from "../components/CandidateList.jsx";
import CrystalViewer from "../components/CrystalViewer.jsx";

export default function CandidateResults({
  candidates,
  selectedCandidate,
  onSelectCandidate,
  recentRuns,
  onLoadRun,
}) {
  return (
    <div>
      {recentRuns && recentRuns.length > 0 && (
        <div className="card">
          <div className="card-title">
            <span>Saved Discovery Runs ({recentRuns.length})</span>
          </div>
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
            {recentRuns.slice(0, 6).map((run) => (
              <button
                key={run.run_id}
                type="button"
                className="btn btn-secondary"
                style={{ fontSize: "0.78rem", padding: "0.35rem 0.68rem" }}
                onClick={() => onLoadRun(run)}
              >
                {run.target_formula} ({run.dataset_name}) · {run.adaptive_mutation ? "Adaptive" : "Fixed"}
              </button>
            ))}
          </div>
        </div>
      )}

      <CandidateList
        candidates={candidates}
        selectedId={selectedCandidate?.candidate_id}
        onSelect={onSelectCandidate}
      />

      {selectedCandidate && <CrystalViewer candidate={selectedCandidate} height={360} />}
    </div>
  );
}
