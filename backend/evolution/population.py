"""Population data structures for evolutionary crystal discovery."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pymatgen.core import Structure

from backend.crystal.validation import ValidationResult
from backend.screening.chgnet_screening import ScreeningResult
from backend.screening.stability import StabilityAnalysis
from backend.utils.helpers import structure_fingerprint_id


@dataclass
class CandidateIndividual:
    """Single crystal candidate in the evolutionary population."""

    candidate_id: str
    structure: Structure
    generation: int = 0
    origin: str = "init"
    operation: str = "init"
    mutation_strength: float = 1.0
    parent_ids: List[str] = field(default_factory=list)
    fitness: float = 0.0
    fitness_components: Dict[str, float] = field(default_factory=dict)
    fitness_formula: str = ""
    fitness_weights: Dict[str, float] = field(default_factory=dict)
    energy_per_atom: Optional[float] = None
    e_above_hull: Optional[float] = None
    e_hull_status: str = "unavailable"
    max_force: Optional[float] = None
    novelty_score: float = 0.0
    is_valid: bool = True
    relaxation_status: str = "not_relaxed"
    relaxation_comparison: Dict[str, Any] = field(default_factory=dict)
    validation: Optional[ValidationResult] = None
    screening: Optional[ScreeningResult] = None
    stability: Optional[StabilityAnalysis] = None
    rationale: str = ""
    export_paths: Dict[str, str] = field(default_factory=dict)

    @property
    def formula(self) -> str:
        """Reduced chemical formula of the candidate crystal."""
        return self.structure.composition.reduced_formula

    @property
    def elements(self) -> List[str]:
        return [el.symbol for el in self.structure.composition.elements]

    @property
    def fingerprint(self) -> str:
        return structure_fingerprint_id(self.structure)

    @classmethod
    def from_structure(
        cls,
        structure: Structure,
        generation: int = 0,
        origin: str = "init",
        operation: str = "init",
        mutation_strength: float = 1.0,
        parent_ids: Optional[List[str]] = None,
        rationale: str = "",
    ) -> "CandidateIndividual":
        cid = f"g{generation}_{structure_fingerprint_id(structure)}"
        return cls(
            candidate_id=cid,
            structure=structure,
            generation=generation,
            origin=origin,
            operation=operation,
            mutation_strength=float(mutation_strength),
            parent_ids=parent_ids or [],
            rationale=rationale,
        )

    def to_summary_dict(self) -> Dict[str, Any]:
        """Serialize candidate metadata, CIF, POSCAR, and normalized metrics."""
        lat = self.structure.lattice
        sg_sym = self.validation.spacegroup_symbol if self.validation else "P1"
        sg_num = self.validation.spacegroup_number if self.validation else 1
        # Ensure formula, elements, atom_count, lattice, sites, CIF, and POSCAR
        # all come directly from the exact `self.structure` object.
        if self.screening and not self.screening.is_compatible:
            e_per_atom = None
            max_f = None
        else:
            e_per_atom = (
                round(float(self.energy_per_atom), 5)
                if self.energy_per_atom is not None
                else None
            )
            max_f = (
                round(float(self.max_force), 5) if self.max_force is not None else None
            )

        if self.relaxation_status == "converged":
            relax_outcome = "converged"
        elif self.relaxation_status == "max_steps_reached":
            relax_outcome = "not_converged"
        elif self.relaxation_status == "failed":
            relax_outcome = "failed"
        else:
            relax_outcome = "not_attempted"

        return {
            "candidate_id": self.candidate_id,
            "fingerprint": self.fingerprint,
            "formula": self.formula,
            "full_formula": self.structure.composition.formula,
            "elements": self.elements,
            "atom_count": len(self.structure),
            "num_sites": len(self.structure),
            "generation": self.generation,
            "origin": self.origin,
            "operation": self.operation,
            "mutation_strength": round(float(self.mutation_strength), 4),
            "parent_ids": self.parent_ids,
            "fitness": round(float(self.fitness), 5),
            "fitness_components": {
                k: round(float(v), 5) for k, v in self.fitness_components.items()
            },
            "fitness_formula": self.fitness_formula,
            "fitness_weights": self.fitness_weights,
            "energy_per_atom": e_per_atom,
            "e_above_hull": round(float(self.e_above_hull), 5)
            if self.e_above_hull is not None
            else None,
            "e_hull_status": self.e_hull_status,
            "max_force": max_f,
            "novelty_score": round(float(self.novelty_score), 4),
            "is_valid": self.is_valid,
            "relaxation_status": self.relaxation_status,
            "relaxation_outcome": relax_outcome,
            "relaxation_comparison": self.relaxation_comparison,
            "backend_used": self.screening.backend_used if self.screening else None,
            "chgnet_compatible": bool(self.screening.is_compatible) if self.screening else None,
            "chgnet_evaluation_failed": bool(getattr(self.screening, "evaluation_failed", False)) if self.screening else False,
            "compatibility_reasons": list(self.screening.compatibility_reasons) if self.screening else [],
            "validation_reasons": list(self.validation.reasons) if self.validation else [],
            "spacegroup_symbol": sg_sym,
            "spacegroup_number": sg_num,
            "volume": round(float(lat.volume), 3),
            "density": round(float(self.structure.density), 4),
            "lattice": {
                "a": round(float(lat.a), 4),
                "b": round(float(lat.b), 4),
                "c": round(float(lat.c), 4),
                "alpha": round(float(lat.alpha), 2),
                "beta": round(float(lat.beta), 2),
                "gamma": round(float(lat.gamma), 2),
            },
            "sites": [
                {
                    "species": str(site.specie),
                    "frac_coords": [round(float(x), 5) for x in site.frac_coords],
                    "coords": [round(float(x), 5) for x in site.coords],
                }
                for site in self.structure
            ],
            "cif": str(self.structure.to(fmt="cif")),
            "poscar": str(self.structure.to(fmt="poscar")),
            "rationale": self.rationale,
            "validation": self.validation.to_dict() if self.validation else None,
            "stability": self.stability.to_dict() if self.stability else None,
            "export_paths": self.export_paths,
        }


class Population:
    """Manages a generation of CandidateIndividual instances."""

    def __init__(self, individuals: Optional[List[CandidateIndividual]] = None) -> None:
        self.individuals: List[CandidateIndividual] = list(individuals or [])

    def add(self, individual: CandidateIndividual) -> None:
        self.individuals.append(individual)

    def extend(self, items: List[CandidateIndividual]) -> None:
        self.individuals.extend(items)

    def sort_by_fitness(self, descending: bool = True) -> List[CandidateIndividual]:
        self.individuals.sort(key=lambda ind: ind.fitness, reverse=descending)
        return self.individuals

    def top_k(self, k: int) -> List[CandidateIndividual]:
        return sorted(self.individuals, key=lambda ind: ind.fitness, reverse=True)[: max(0, k)]

    def valid_individuals(self) -> List[CandidateIndividual]:
        return [ind for ind in self.individuals if ind.is_valid]

    def deduplicate(self) -> None:
        """Keep the highest-fitness individual per structural fingerprint."""
        seen: Dict[str, CandidateIndividual] = {}
        for ind in self.individuals:
            fp = ind.fingerprint
            if fp not in seen or ind.fitness > seen[fp].fitness:
                seen[fp] = ind
        self.individuals = list(seen.values())

    def __len__(self) -> int:
        return len(self.individuals)
