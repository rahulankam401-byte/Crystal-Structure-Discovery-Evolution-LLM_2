"""Structural diversity and novelty metrics across crystal populations."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
from pymatgen.core import Structure

from backend.evolution.population import CandidateIndividual


class DiversityCalculator:
    """Computes pairwise structural feature distances and population diversity."""

    def structure_vector(self, structure: Structure) -> np.ndarray:
        """Build a compact, scale-invariant descriptor vector for diversity comparison."""
        lat = structure.lattice
        lengths = np.sort(np.array([lat.a, lat.b, lat.c], dtype=float))
        angles = np.array([lat.alpha, lat.beta, lat.gamma], dtype=float) / 180.0
        vol_per_atom = structure.volume / max(1, len(structure))
        density = float(structure.density)

        # Radial pair distance histogram (0.8 A to 6.0 A)
        dist_mat = structure.distance_matrix
        if len(structure) > 1:
            tri = dist_mat[np.triu_indices(len(structure), k=1)]
            hist, _ = np.histogram(tri, bins=8, range=(0.8, 6.0), density=False)
            hist = hist.astype(float) / max(1.0, float(np.sum(hist)))
        else:
            hist = np.zeros(8, dtype=float)

        return np.concatenate(
            [
                lengths / 10.0,
                angles,
                np.array([vol_per_atom / 30.0, density / 10.0], dtype=float),
                hist,
            ]
        )

    def pairwise_distance(self, s1: Structure, s2: Structure) -> float:
        """Normalized Euclidean distance between two crystal descriptor vectors."""
        v1 = self.structure_vector(s1)
        v2 = self.structure_vector(s2)
        dist = float(np.linalg.norm(v1 - v2))
        return float(1.0 - np.exp(-dist))

    def population_diversity(self, individuals: Sequence[CandidateIndividual]) -> float:
        """Average pairwise structural distance across the population in [0, 1]."""
        if len(individuals) < 2:
            return 0.0
        vecs = [self.structure_vector(ind.structure) for ind in individuals]
        dists: List[float] = []
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                d = float(np.linalg.norm(vecs[i] - vecs[j]))
                dists.append(float(1.0 - np.exp(-d)))
        return float(np.mean(dists)) if dists else 0.0

    def novelty_scores(
        self,
        individuals: Sequence[CandidateIndividual],
        reference_structures: Sequence[Structure] = (),
    ) -> List[float]:
        """Compute novelty score [0, 1] per candidate relative to peers and references."""
        if not individuals:
            return []
        pop_vecs = [self.structure_vector(ind.structure) for ind in individuals]
        ref_vecs = [self.structure_vector(s) for s in reference_structures]

        scores: List[float] = []
        for idx, vec in enumerate(pop_vecs):
            peer_dists = [
                float(np.linalg.norm(vec - other))
                for j, other in enumerate(pop_vecs)
                if j != idx
            ]
            ref_dists = [float(np.linalg.norm(vec - rvec)) for rvec in ref_vecs]
            all_dists = peer_dists + ref_dists
            if not all_dists:
                scores.append(0.5)
            else:
                nearest = min(all_dists)
                scores.append(float(1.0 - np.exp(-nearest * 1.5)))
        return scores
