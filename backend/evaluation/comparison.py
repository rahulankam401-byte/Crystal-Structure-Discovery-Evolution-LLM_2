"""Side-by-side comparison helpers for fixed vs. adaptive evolution runs."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from backend.evaluation.metrics import DiscoveryMetrics
from backend.evolution.evolution_engine import EvolutionResult


class StrategyComparator:
    """Computes deltas and aggregate win statistics between fixed and adaptive runs."""

    @staticmethod
    def compare_runs(
        baseline: EvolutionResult,
        challenger: EvolutionResult,
    ) -> Dict[str, Any]:
        base_m = DiscoveryMetrics.compute(baseline.all_unique_candidates)
        chal_m = DiscoveryMetrics.compute(challenger.all_unique_candidates)

        fitness_delta = chal_m["best_fitness"] - base_m["best_fitness"]
        diversity_delta = chal_m["diversity"] - base_m["diversity"]
        validity_delta = chal_m["valid_rate"] - base_m["valid_rate"]
        unique_delta = chal_m["unique_structure_count"] - base_m["unique_structure_count"]

        energy_delta = None
        if (
            base_m["min_energy_per_atom"] is not None
            and chal_m["min_energy_per_atom"] is not None
        ):
            energy_delta = round(
                float(chal_m["min_energy_per_atom"] - base_m["min_energy_per_atom"]), 5
            )

        winner = "adaptive" if fitness_delta >= 0 else "fixed"
        return {
            "winner": winner,
            "fitness_delta": round(float(fitness_delta), 5),
            "energy_delta_per_atom": energy_delta,
            "diversity_delta": round(float(diversity_delta), 4),
            "validity_delta": round(float(validity_delta), 4),
            "unique_structure_delta": int(unique_delta),
        }

    @staticmethod
    def aggregate(records: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not records:
            return {
                "num_targets": 0,
                "adaptive_wins": 0,
                "fixed_wins": 0,
                "mean_fitness_delta": 0.0,
                "mean_diversity_delta": 0.0,
                "mean_validity_delta": 0.0,
                "mean_unique_delta": 0.0,
            }

        adaptive_wins = sum(1 for r in records if r["comparison"]["winner"] == "adaptive")
        fixed_wins = len(records) - adaptive_wins
        fit_deltas = [r["comparison"]["fitness_delta"] for r in records]
        div_deltas = [r["comparison"]["diversity_delta"] for r in records]
        val_deltas = [r["comparison"]["validity_delta"] for r in records]
        uniq_deltas = [r["comparison"]["unique_structure_delta"] for r in records]

        return {
            "num_targets": len(records),
            "adaptive_wins": adaptive_wins,
            "fixed_wins": fixed_wins,
            "mean_fitness_delta": round(float(np.mean(fit_deltas)), 5),
            "mean_diversity_delta": round(float(np.mean(div_deltas)), 4),
            "mean_validity_delta": round(float(np.mean(val_deltas)), 4),
            "mean_unique_delta": round(float(np.mean(uniq_deltas)), 2),
        }
