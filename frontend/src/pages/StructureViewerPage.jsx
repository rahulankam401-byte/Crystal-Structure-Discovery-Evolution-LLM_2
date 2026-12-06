import React, { useState } from "react";
import { api } from "../services/api.js";
import CrystalViewer from "../components/CrystalViewer.jsx";

export default function StructureViewerPage({ candidate, onUpdateCandidate }) {
  const [screeningOut, setScreeningOut] = useState(null);
  const [validationOut, setValidationOut] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const handleValidate = async () => {
    if (!candidate?.cif) return;
    setBusy(true);
    setError("");
    try {
      const res = await api.validateCif(candidate.cif);
      setValidationOut(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleScreen = async (relax) => {
    if (!candidate?.cif) return;
    setBusy(true);
    setError("");
    try {
      const res = await api.screenCif(candidate.cif, relax);
      setScreeningOut(res);
      if (relax && res.cif && onUpdateCandidate) {
        onUpdateCandidate({ ...candidate, cif: res.cif });
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      {error && <div className="error-banner">{error}</div>}

      <CrystalViewer candidate={candidate} height={440} />

      {candidate && (
        <div className="card">
          <div className="card-title">
            <span>On-Demand Pymatgen Validation &amp; ML Screening</span>
            <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
              <button type="button" className="btn btn-secondary" disabled={busy} onClick={handleValidate}>
                Validate Geometry
              </button>
              <button type="button" className="btn btn-secondary" disabled={busy} onClick={() => handleScreen(false)}>
                Single-Point Screen
              </button>
              <button type="button" className="btn btn-primary" disabled={busy} onClick={() => handleScreen(true)}>
                Relax &amp; Screen
              </button>
            </div>
          </div>

          <div className="two-col">
            {validationOut && (
              <div className="metric-tile">
                <div className="metric-label">Validation Result</div>
                <p style={{ margin: "0.4rem 0", fontSize: "0.84rem" }}>
                  Valid: <strong>{validationOut.is_valid ? "Yes" : "No"}</strong> ·
                  Min Distance: {validationOut.min_distance} Å ·
                  Vol/atom: {validationOut.volume_per_atom} Å³ ·
                  Spacegroup: {validationOut.spacegroup_symbol} (#{validationOut.spacegroup_number})
                </p>
                {validationOut.reasons?.length > 0 && (
                  <div style={{ color: "#fca5a5", fontSize: "0.8rem" }}>
                    {validationOut.reasons.join("; ")}
                  </div>
                )}
              </div>
            )}

            {screeningOut && (
              <div className="metric-tile">
                <div className="metric-label">
                  Screening Output ({screeningOut.screening.backend_used})
                </div>
                <p style={{ margin: "0.4rem 0", fontSize: "0.84rem" }}>
                  E/atom: <strong>{screeningOut.screening.energy_per_atom} eV</strong> ·
                  Max Force: {screeningOut.screening.max_force} eV/Å ·
                  E_hull: {screeningOut.stability.e_above_hull ?? "unavailable"}
                </p>
                <div style={{ color: "#94a3b8", fontSize: "0.76rem" }}>
                  {screeningOut.stability.availability_reason}
                </div>
              </div>
            )}
          </div>

          {candidate.sites && (
            <div className="table-wrap" style={{ marginTop: "0.75rem" }}>
              <table>
                <thead>
                  <tr>
                    <th>Site</th>
                    <th>Species</th>
                    <th>Frac X</th>
                    <th>Frac Y</th>
                    <th>Frac Z</th>
                  </tr>
                </thead>
                <tbody>
                  {candidate.sites.map((s, idx) => (
                    <tr key={idx}>
                      <td>{idx + 1}</td>
                      <td><strong>{s.species}</strong></td>
                      <td>{s.frac_coords[0].toFixed(4)}</td>
                      <td>{s.frac_coords[1].toFixed(4)}</td>
                      <td>{s.frac_coords[2].toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
