"""Honest thermodynamic stability and phase-diagram E_hull analysis."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition, Structure

logger = logging.getLogger(__name__)


@dataclass
class StabilityAnalysis:
    """Thermodynamic stability summary without fabricated E_hull or experimental claims."""

    predicted_energy_per_atom: float
    e_above_hull: Optional[float]
    e_hull_status: str  # computed | unavailable
    stability_label: str  # on_or_near_hull_ml | above_hull_ml | hull_unavailable
    availability_reason: str
    scientific_disclaimer: str = (
        "ML interatomic potential / surrogate screening estimate only; "
        "not DFT and not proof of experimental synthesizability."
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "predicted_energy_per_atom": round(self.predicted_energy_per_atom, 5),
            "e_above_hull": round(self.e_above_hull, 5) if self.e_above_hull is not None else None,
            "e_hull_status": self.e_hull_status,
            "stability_label": self.stability_label,
            "availability_reason": self.availability_reason,
            "scientific_disclaimer": self.scientific_disclaimer,
        }


class StabilityAnalyzer:
    """Computes E_above_hull strictly when a complete compatible PhaseDiagram is provided."""

    def __init__(
        self,
        competing_pd_entries: Optional[Sequence[PDEntry]] = None,
        hull_threshold: float = 0.08,
    ) -> None:
        self.competing_pd_entries = list(competing_pd_entries or [])
        self.hull_threshold = hull_threshold

    def analyze(
        self,
        structure: Structure,
        predicted_energy_per_atom: float,
    ) -> StabilityAnalysis:
        """Compute E_above_hull only if all elemental endpoints exist in competing_pd_entries."""
        comp = structure.composition
        elements = {el.symbol for el in comp.elements}

        if not self.competing_pd_entries:
            return StabilityAnalysis(
                predicted_energy_per_atom=float(predicted_energy_per_atom),
                e_above_hull=None,
                e_hull_status="unavailable",
                stability_label="hull_unavailable",
                availability_reason=(
                    "No compatible competing-phase reference energies provided; "
                    "raw screening energy is not E_hull."
                ),
            )

        # Verify all elemental endpoints for this chemical system are covered in competing_pd_entries
        covered_elements: set[str] = set()
        relevant_entries: List[PDEntry] = []
        for entry in self.competing_pd_entries:
            entry_elems = {el.symbol for el in entry.composition.elements}
            if entry_elems.issubset(elements):
                relevant_entries.append(entry)
                if len(entry_elems) == 1:
                    covered_elements.update(entry_elems)

        missing_endpoints = elements - covered_elements
        if missing_endpoints:
            return StabilityAnalysis(
                predicted_energy_per_atom=float(predicted_energy_per_atom),
                e_above_hull=None,
                e_hull_status="unavailable",
                stability_label="hull_unavailable",
                availability_reason=(
                    f"Incomplete phase diagram: missing elemental reference endpoints for {sorted(missing_endpoints)}."
                ),
            )

        try:
            cand_entry = PDEntry(comp, float(predicted_energy_per_atom) * comp.num_atoms)
            pd = PhaseDiagram(relevant_entries + [cand_entry])
            e_hull = max(0.0, float(pd.get_e_above_hull(cand_entry)))
            label = (
                "on_or_near_hull_ml"
                if e_hull <= 0.025
                else ("metastable_ml_estimate" if e_hull <= self.hull_threshold else "above_hull_ml")
            )
            return StabilityAnalysis(
                predicted_energy_per_atom=float(predicted_energy_per_atom),
                e_above_hull=e_hull,
                e_hull_status="computed",
                stability_label=label,
                availability_reason="Computed against supplied compatible PhaseDiagram entries.",
            )
        except Exception as exc:
            logger.warning("PhaseDiagram E_hull calculation failed: %s", exc)
            return StabilityAnalysis(
                predicted_energy_per_atom=float(predicted_energy_per_atom),
                e_above_hull=None,
                e_hull_status="unavailable",
                stability_label="hull_unavailable",
                availability_reason=f"PhaseDiagram error: {exc}",
            )
