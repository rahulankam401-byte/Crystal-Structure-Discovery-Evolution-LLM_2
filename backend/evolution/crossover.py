"""Crystal crossover operator blending lattice and atomic motifs from two parents."""

from __future__ import annotations

from typing import Optional

import numpy as np
from pymatgen.core import Lattice, Structure

from backend.config import settings
from backend.evolution.population import CandidateIndividual


class CrystalCrossover:
    """Combines lattice geometry and fractional atomic motifs from two parent crystals."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed if seed is not None else settings.random_seed)

    def crossover(
        self,
        parent_a: CandidateIndividual,
        parent_b: CandidateIndividual,
        generation: int,
    ) -> CandidateIndividual:
        """Create a child crystal by interpolating lattice parameters and mixing site coordinates."""
        sa = parent_a.structure
        sb = parent_b.structure

        # Blend lattice parameters with random interpolation weight alpha
        alpha = float(self.rng.uniform(0.3, 0.7))
        a = alpha * sa.lattice.a + (1.0 - alpha) * sb.lattice.a
        b = alpha * sa.lattice.b + (1.0 - alpha) * sb.lattice.b
        c = alpha * sa.lattice.c + (1.0 - alpha) * sb.lattice.c
        ang_alpha = alpha * sa.lattice.alpha + (1.0 - alpha) * sb.lattice.alpha
        ang_beta = alpha * sa.lattice.beta + (1.0 - alpha) * sb.lattice.beta
        ang_gamma = alpha * sa.lattice.gamma + (1.0 - alpha) * sb.lattice.gamma
        child_lattice = Lattice.from_parameters(a, b, c, ang_alpha, ang_beta, ang_gamma)

        # If both parents have identical species length & ordering, perform cut-and-splice / blend
        if len(sa) == len(sb) and [str(s) for s in sa.species] == [str(s) for s in sb.species]:
            cut = float(self.rng.uniform(0.3, 0.7))
            coords = []
            for idx in range(len(sa)):
                if sa.frac_coords[idx][2] < cut:
                    coords.append(sa.frac_coords[idx])
                else:
                    coords.append(sb.frac_coords[idx])
            child_coords = np.mod(np.array(coords, dtype=float), 1.0)
            child_struct = Structure(
                child_lattice, sa.species, child_coords, coords_are_cartesian=False
            )
            rationale = f"Cut-and-splice crossover (z_cut={cut:.2f}, lattice_blend={alpha:.2f})."
        else:
            # Inherit primary parent's site motif onto blended lattice with mild relaxation jitter
            jitter = self.rng.normal(0.0, 0.015, size=sa.frac_coords.shape)
            child_coords = np.mod(sa.frac_coords + jitter, 1.0)
            child_struct = Structure(
                child_lattice, sa.species, child_coords, coords_are_cartesian=False
            )
            rationale = f"Lattice-blended motif crossover (lattice_blend={alpha:.2f})."

        return CandidateIndividual.from_structure(
            structure=child_struct,
            generation=generation,
            origin="crossover",
            parent_ids=[parent_a.candidate_id, parent_b.candidate_id],
            rationale=rationale,
        )
