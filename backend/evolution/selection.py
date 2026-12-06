"""Parent and survivor selection operators."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from backend.config import settings
from backend.evolution.population import CandidateIndividual


class ParentSelector:
    """Tournament, roulette, and elitist survivor selection for crystal populations."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed if seed is not None else settings.random_seed)

    def tournament_select(
        self,
        population: List[CandidateIndividual],
        num_parents: int,
        tournament_size: int = 3,
    ) -> List[CandidateIndividual]:
        """Select parents via k-way fitness tournament with replacement."""
        if not population:
            return []
        k = max(1, min(tournament_size, len(population)))
        selected: List[CandidateIndividual] = []
        for _ in range(num_parents):
            contenders_idx = self.rng.choice(len(population), size=k, replace=False)
            contenders = [population[int(i)] for i in contenders_idx]
            winner = max(contenders, key=lambda ind: ind.fitness)
            selected.append(winner)
        return selected

    def select_survivors(
        self,
        population: List[CandidateIndividual],
        target_size: int,
        elite_count: int = 2,
    ) -> List[CandidateIndividual]:
        """Retain top elites and fill remaining slots via fitness-weighted tournament."""
        if not population:
            return []
        ranked = sorted(population, key=lambda ind: ind.fitness, reverse=True)
        elites = ranked[: min(elite_count, target_size, len(ranked))]
        remaining_pool = ranked[len(elites) :]
        needed = max(0, target_size - len(elites))
        if not remaining_pool or needed == 0:
            return elites

        chosen = self.tournament_select(remaining_pool, num_parents=needed, tournament_size=2)
        return elites + chosen
