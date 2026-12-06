"""Quantitative metrics for crystal discovery runs without mixing unnormalized units."""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np

from backend.evolution.diversity import DiversityCalculator
from backend.evolution.population import CandidateIndividual


class DiscoveryMetrics:
    """Computes validity, uniqueness, diversity, relaxation rate, and energy/fitness summaries."""

    @staticmethod
    def compute(candidates: Sequence[CandidateIndividual]) -> Dict[str, Any]:
        if not candidates:
            return {
                "total_candidates": 0,
                "valid_rate": 0.0,
                "relaxation_success_rate": 0.0,
                "unique_structure_count": 0,
                "uniqueness_rate": 0.0,
                "mean_novelty": 0.0,
                "diversity": 0.0,
                "best_fitness": 0.0,
                "mean_fitness": 0.0,
                "min_energy_per_atom": None,
                "mean_energy_per_atom": None,
                "min_e_above_hull": None,
                "e_hull_available_count": 0,
                "mean_max_force": None,
            }

        valid = [c for c in candidates if c.is_valid]
        energies = [c.energy_per_atom for c in valid if c.energy_per_atom is not None]
        forces = [c.max_force for c in valid if c.max_force is not None]
        hulls = [
            c.e_above_hull
            for c in valid
            if c.e_hull_status == "computed" and c.e_above_hull is not None
        ]
        relaxed_converged = [c for c in valid if c.relaxation_status == "converged"]
        unique_fps = {c.fingerprint for c in candidates}

        div_calc = DiversityCalculator()
        diversity = div_calc.population_diversity(candidates)

        return {
            "total_candidates": len(candidates),
            "valid_rate": round(len(valid) / len(candidates), 4),
            "relaxation_success_rate": round(len(relaxed_converged) / max(1, len(valid)), 4)
            if valid
            else 0.0,
            "unique_structure_count": len(unique_fps),
            "uniqueness_rate": round(len(unique_fps) / len(candidates), 4),
            "mean_novelty": round(float(np.mean([c.novelty_score for c in candidates])), 4),
            "diversity": round(diversity, 4),
            "best_fitness": round(float(max(c.fitness for c in candidates)), 5),
            "mean_fitness": round(float(np.mean([c.fitness for c in candidates])), 5),
            "min_energy_per_atom": round(float(min(energies)), 5) if energies else None,
            "mean_energy_per_atom": round(float(np.mean(energies)), 5) if energies else None,
            "min_e_above_hull": round(float(min(hulls)), 5) if hulls else None,
            "e_hull_available_count": len(hulls),
            "mean_max_force": round(float(np.mean(forces)), 5) if forces else None,
        }
