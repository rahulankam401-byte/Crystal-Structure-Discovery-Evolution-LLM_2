"""Normalized multi-objective fitness evaluation for crystal candidates (CHGNet + Pymatgen + Diversity)."""

from __future__ import annotations

import math
from typing import Optional, Sequence

from backend.crystal.validation import CrystalValidator
from backend.evolution.population import CandidateIndividual
from backend.screening.chgnet_screening import CHGNetScreener
from backend.screening.relaxation import StructureRelaxer
from backend.screening.stability import StabilityAnalyzer


class FitnessEvaluator:
    """Scores crystal candidates using explicitly normalized [0, 1] sub-metrics.

    Units, bounds, and optimization directions (all mapped monotonically into [0, 1] unless invalid):
      - energy_score   [unitless in (0, 1)]: 1 / (1 + exp(0.45 * (E_chgnet + 4.5))), E_chgnet in eV/atom.
                       Lower CHGNet potential energy -> strictly higher energy_score (d/dE < 0).
      - force_score    [unitless in (0, 1]]: exp(-max(0, F_max) / 1.0), F_max in eV/A.
                       Lower residual atomic force -> strictly higher force_score (d/dF < 0).
      - novelty_score  [unitless in [0, 1]]: mean normalized structural distance to population/references.
                       Higher structural novelty/diversity -> strictly higher novelty_score (d/dN > 0).
      - symmetry_score [unitless in [0, 1]]: (spacegroup_number - 1) / 229.0.
                       Higher crystallographic symmetry -> higher symmetry_score.
      - hull_score     [unitless in (0, 1]]: exp(-max(0, E_hull) / 0.15), E_hull in eV/atom.
                       Applied ONLY when a valid compatible PhaseDiagram E_above_hull is computed.

    Weighting regimes (weights sum strictly to 1.00):
      1. Standard CHGNet screening (no PhaseDiagram E_hull computed):
         fitness = 0.55 * energy_score + 0.20 * force_score + 0.20 * novelty_score + 0.05 * symmetry_score
      2. When valid PhaseDiagram E_hull is computed:
         fitness = 0.45 * energy_score + 0.20 * hull_score + 0.15 * force_score + 0.15 * novelty_score + 0.05 * symmetry_score
      3. When CHGNet is unsupported (e.g. Z > 94) or fails evaluation:
         fitness = 0.80 * novelty_score + 0.20 * symmetry_score
    """

    def __init__(
        self,
        validator: Optional[CrystalValidator] = None,
        screener: Optional[CHGNetScreener] = None,
        relaxer: Optional[StructureRelaxer] = None,
        stability_analyzer: Optional[StabilityAnalyzer] = None,
        relax_candidates: bool = True,
        allowed_elements: Optional[Sequence[str]] = None,
        expected_formula: Optional[str] = None,
        preserve_stoichiometry: bool = True,
    ) -> None:
        self.validator = validator or CrystalValidator()
        self.screener = screener or CHGNetScreener()
        self.relaxer = relaxer or StructureRelaxer(screener=self.screener)
        self.stability_analyzer = stability_analyzer or StabilityAnalyzer()
        self.relax_candidates = relax_candidates
        self.allowed_elements = list(allowed_elements) if allowed_elements else None
        self.expected_formula = expected_formula
        self.preserve_stoichiometry = preserve_stoichiometry

    @staticmethod
    def normalize_energy(energy_per_atom: float) -> float:
        """Map raw potential energy/atom (eV/atom) smoothly into (0, 1); lower E gives higher score."""
        exponent = max(-30.0, min(30.0, 0.45 * (energy_per_atom + 4.5)))
        return float(1.0 / (1.0 + math.exp(exponent)))

    @staticmethod
    def normalize_force(max_force: float) -> float:
        """Map residual max force (eV/A) smoothly into (0, 1]; lower force gives higher score."""
        return float(math.exp(-max(0.0, max_force) / 1.0))

    def evaluate(
        self,
        individual: CandidateIndividual,
        novelty_score: Optional[float] = None,
    ) -> CandidateIndividual:
        """Validate first (reject invalid before screening), then relax, CHGNet-screen, and score."""
        val_res = self.validator.validate(
            individual.structure,
            allowed_elements=self.allowed_elements,
            expected_formula=self.expected_formula,
            preserve_stoichiometry=self.preserve_stoichiometry,
        )
        individual.validation = val_res
        individual.is_valid = val_res.is_valid

        if not val_res.is_valid:
            individual.fitness = -0.1 * len(val_res.reasons)
            individual.fitness_components = {"validity_penalty": individual.fitness}
            individual.fitness_weights = {"validity_penalty": 1.0}
            individual.fitness_formula = "-0.1 * len(validation_errors)"
            individual.energy_per_atom = None
            individual.e_above_hull = None
            individual.e_hull_status = "unavailable"
            individual.max_force = None
            individual.relaxation_status = "skipped_invalid"
            return individual

        # Compatibility gate before CHGNet screening/relaxation
        compatible, _ = self.screener.check_compatibility(individual.structure)
        if not compatible:
            if novelty_score is not None:
                individual.novelty_score = float(max(0.0, min(1.0, novelty_score)))
            sym_score = float(max(0.0, min(1.0, (val_res.spacegroup_number - 1) / 229.0)))
            individual.screening = self.screener.predict(individual.structure)
            individual.energy_per_atom = None
            individual.e_above_hull = None
            individual.e_hull_status = "unavailable"
            individual.max_force = None
            individual.relaxation_status = "unsupported_chgnet"
            individual.fitness_components = {
                "novelty_score": individual.novelty_score,
                "symmetry_score": sym_score,
            }
            individual.fitness_weights = {"novelty_score": 0.80, "symmetry_score": 0.20}
            individual.fitness_formula = "0.80 * novelty_score + 0.20 * symmetry_score (CHGNet unsupported)"
            individual.fitness = float(0.80 * individual.novelty_score + 0.20 * sym_score)
            return individual

        if self.relax_candidates:
            relax_res = self.relaxer.relax(individual.structure)
            individual.relaxation_status = relax_res.status
            individual.relaxation_comparison = relax_res.comparison
            if relax_res.status in ("converged", "max_steps_reached"):
                post_val = self.validator.validate(
                    relax_res.relaxed_structure,
                    allowed_elements=self.allowed_elements,
                    expected_formula=self.expected_formula,
                    preserve_stoichiometry=self.preserve_stoichiometry,
                )
                if post_val.is_valid:
                    individual.structure = relax_res.relaxed_structure
                    val_res = post_val
                    individual.validation = post_val
        else:
            individual.relaxation_status = "not_relaxed"

        screen_res = self.screener.predict(individual.structure)
        if not screen_res.is_compatible:
            if novelty_score is not None:
                individual.novelty_score = float(max(0.0, min(1.0, novelty_score)))
            sym_score = float(max(0.0, min(1.0, (val_res.spacegroup_number - 1) / 229.0)))
            individual.screening = screen_res
            individual.energy_per_atom = None
            individual.e_above_hull = None
            individual.e_hull_status = "unavailable"
            individual.max_force = None
            if screen_res.evaluation_failed:
                individual.relaxation_status = "failed"
            individual.fitness_components = {
                "novelty_score": individual.novelty_score,
                "symmetry_score": sym_score,
            }
            individual.fitness_weights = {"novelty_score": 0.80, "symmetry_score": 0.20}
            individual.fitness_formula = "0.80 * novelty_score + 0.20 * symmetry_score (CHGNet evaluation unavailable)"
            individual.fitness = float(0.80 * individual.novelty_score + 0.20 * sym_score)
            return individual

        stability_res = self.stability_analyzer.analyze(
            individual.structure,
            predicted_energy_per_atom=screen_res.energy_per_atom,
        )

        individual.screening = screen_res
        individual.stability = stability_res
        individual.energy_per_atom = screen_res.energy_per_atom
        individual.e_above_hull = stability_res.e_above_hull
        individual.e_hull_status = stability_res.e_hull_status
        individual.max_force = screen_res.max_force

        if novelty_score is not None:
            individual.novelty_score = float(max(0.0, min(1.0, novelty_score)))

        energy_score = self.normalize_energy(screen_res.energy_per_atom)
        force_score = self.normalize_force(screen_res.max_force)
        novelty_term = individual.novelty_score
        sym_score = float(max(0.0, min(1.0, (val_res.spacegroup_number - 1) / 229.0)))

        if stability_res.e_hull_status == "computed" and stability_res.e_above_hull is not None:
            hull_score = float(math.exp(-max(0.0, stability_res.e_above_hull) / 0.15))
            weights = {
                "energy_score": 0.45,
                "hull_score": 0.20,
                "force_score": 0.15,
                "novelty_score": 0.15,
                "symmetry_score": 0.05,
            }
            fitness = (
                0.45 * energy_score
                + 0.20 * hull_score
                + 0.15 * force_score
                + 0.15 * novelty_term
                + 0.05 * sym_score
            )
            components = {
                "energy_score": energy_score,
                "hull_score": hull_score,
                "force_score": force_score,
                "novelty_score": novelty_term,
                "symmetry_score": sym_score,
            }
            formula_str = "0.45*E_chgnet + 0.20*E_hull + 0.15*Force + 0.15*Novelty + 0.05*Symmetry"
        else:
            weights = {
                "energy_score": 0.55,
                "force_score": 0.20,
                "novelty_score": 0.20,
                "symmetry_score": 0.05,
            }
            fitness = (
                0.55 * energy_score
                + 0.20 * force_score
                + 0.20 * novelty_term
                + 0.05 * sym_score
            )
            components = {
                "energy_score": energy_score,
                "force_score": force_score,
                "novelty_score": novelty_term,
                "symmetry_score": sym_score,
            }
            formula_str = "0.55*E_chgnet + 0.20*Force + 0.20*Novelty + 0.05*Symmetry"

        individual.fitness_components = components
        individual.fitness_weights = weights
        individual.fitness_formula = formula_str
        individual.fitness = float(fitness)
        return individual
