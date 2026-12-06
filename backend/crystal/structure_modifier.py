"""Applies composition-aware structured modifications to crystal structures."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from pymatgen.core import Element, Lattice, Structure

from backend.config import settings

logger = logging.getLogger(__name__)


class CrystalStructureModifier:
    """Executes deterministic or stochastic crystallographic modification operators."""

    COMPOSITION_PRESERVING_OPS = (
        "lattice_strain",
        "symmetry_preserving_strain",
        "atomic_displacement",
        "volume_scale",
        "shear_deformation",
        "site_swap",
    )

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed if seed is not None else settings.random_seed)

    def apply_modification(
        self,
        structure: Structure,
        proposal: Dict[str, Any],
        allowed_elements: Optional[Sequence[str]] = None,
        preserve_composition: bool = True,
    ) -> Structure:
        """Apply a modification while strictly enforcing composition and element constraints."""
        op = str(proposal.get("operation", "lattice_strain")).lower()
        params = proposal.get("parameters", {}) or {}

        if op == "element_substitution" and preserve_composition:
            logger.debug(
                "Blocked element_substitution because preserve_composition=True; using site_swap."
            )
            op = "site_swap" if len(structure.composition.elements) >= 2 else "lattice_strain"

        if op == "lattice_strain":
            result = self.apply_lattice_strain(
                structure,
                strain_vector=params.get("strain_vector"),
                scale=float(params.get("scale", 1.0)),
                amplitude=float(params.get("amplitude", 0.03)),
            )
        elif op == "symmetry_preserving_strain":
            result = self.apply_symmetry_preserving_strain(
                structure,
                amplitude=float(params.get("amplitude", 0.025)),
            )
        elif op == "atomic_displacement":
            result = self.displace_atoms(
                structure,
                sigma=float(params.get("sigma", 0.025)),
                site_indices=params.get("site_indices"),
            )
        elif op == "element_substitution":
            result = self.substitute_element(
                structure,
                from_element=params.get("from_element"),
                to_element=params.get("to_element"),
                allowed_elements=allowed_elements,
            )
        elif op == "site_swap":
            result = self.swap_sites(structure)
        elif op == "volume_scale":
            factor = float(params.get("factor", 1.02))
            result = self.scale_volume(structure, factor=factor)
        elif op == "shear_deformation":
            result = self.apply_shear(structure, shear_magnitude=float(params.get("shear", 0.03)))
        else:
            perturbed = self.apply_lattice_strain(structure, amplitude=0.02)
            result = self.displace_atoms(perturbed, sigma=0.015)

        if preserve_composition and result.composition.reduced_formula != structure.composition.reduced_formula:
            logger.warning("Modification altered composition unexpectedly; reverting to input structure.")
            return structure.copy()

        if allowed_elements:
            allowed_set = {Element(e).symbol for e in allowed_elements}
            result_elems = {el.symbol for el in result.composition.elements}
            if not result_elems.issubset(allowed_set):
                logger.warning("Modification introduced disallowed elements %s; reverting.", result_elems - allowed_set)
                return structure.copy()

        return result

    def apply_lattice_strain(
        self,
        structure: Structure,
        strain_vector: Optional[Sequence[float]] = None,
        scale: float = 1.0,
        amplitude: float = 0.03,
    ) -> Structure:
        """Apply diagonal/anisotropic strain to lattice vectors."""
        if strain_vector is not None and len(strain_vector) == 3:
            diag = np.clip(np.array(strain_vector, dtype=float), -0.15, 0.15)
        else:
            amp = float(np.clip(amplitude, 0.002, 0.12))
            diag = self.rng.uniform(-amp, amp, size=3)

        strain_matrix = np.diag((1.0 + diag) * float(np.clip(scale, 0.85, 1.15)))
        new_lattice = Lattice(structure.lattice.matrix @ strain_matrix)
        return Structure(new_lattice, structure.species, structure.frac_coords, coords_are_cartesian=False)

    def apply_symmetry_preserving_strain(
        self, structure: Structure, amplitude: float = 0.025
    ) -> Structure:
        """Scale lattice isotropically or along c-axis for tetragonal/hexagonal symmetry preservation."""
        amp = float(np.clip(amplitude, 0.002, 0.10))
        lat = structure.lattice
        if abs(lat.a - lat.b) < 1e-2 and abs(lat.b - lat.c) < 1e-2:
            delta = float(self.rng.uniform(-amp, amp))
            strain = np.diag([1.0 + delta, 1.0 + delta, 1.0 + delta])
        elif abs(lat.a - lat.b) < 1e-2:
            d_ab = float(self.rng.uniform(-amp, amp))
            d_c = float(self.rng.uniform(-amp, amp))
            strain = np.diag([1.0 + d_ab, 1.0 + d_ab, 1.0 + d_c])
        else:
            strain = np.diag(1.0 + self.rng.uniform(-amp, amp, size=3))
        new_lattice = Lattice(lat.matrix @ strain)
        return Structure(new_lattice, structure.species, structure.frac_coords, coords_are_cartesian=False)

    def apply_shear(self, structure: Structure, shear_magnitude: float = 0.03) -> Structure:
        """Apply small symmetric shear deformation to lattice."""
        s = float(np.clip(shear_magnitude, -0.08, 0.08))
        shear = np.eye(3)
        i, j = self.rng.choice([0, 1, 2], size=2, replace=False)
        shear[i, j] = s
        shear[j, i] = s
        new_lattice = Lattice(structure.lattice.matrix @ shear)
        return Structure(new_lattice, structure.species, structure.frac_coords, coords_are_cartesian=False)

    def scale_volume(self, structure: Structure, factor: float = 1.02) -> Structure:
        """Isotropically scale crystal unit cell volume."""
        safe_factor = float(np.clip(factor, 0.78, 1.30))
        linear = safe_factor ** (1.0 / 3.0)
        new_lattice = Lattice(structure.lattice.matrix * linear)
        return Structure(new_lattice, structure.species, structure.frac_coords, coords_are_cartesian=False)

    def displace_atoms(
        self,
        structure: Structure,
        sigma: float = 0.025,
        site_indices: Optional[Sequence[int]] = None,
    ) -> Structure:
        """Perturb fractional coordinates of all or selected sites."""
        coords = np.array(structure.frac_coords, copy=True)
        safe_sigma = float(np.clip(sigma, 0.001, 0.10))
        if site_indices:
            for idx in site_indices:
                if 0 <= int(idx) < len(coords):
                    coords[int(idx)] += self.rng.normal(0.0, safe_sigma, size=3)
        else:
            coords += self.rng.normal(0.0, safe_sigma, size=coords.shape)
        coords = np.mod(coords, 1.0)
        return Structure(structure.lattice, structure.species, coords, coords_are_cartesian=False)

    def swap_sites(self, structure: Structure) -> Structure:
        """Swap two sites with distinct species to explore site ordering while preserving composition."""
        if len(structure) < 2:
            return self.displace_atoms(structure, sigma=0.015)
        species = [str(sp) for sp in structure.species]
        distinct_pairs = [
            (i, j)
            for i in range(len(species))
            for j in range(i + 1, len(species))
            if species[i] != species[j]
        ]
        if not distinct_pairs:
            return self.displace_atoms(structure, sigma=0.02)

        i, j = distinct_pairs[int(self.rng.integers(0, len(distinct_pairs)))]
        new_species = list(structure.species)
        new_species[i], new_species[j] = new_species[j], new_species[i]
        return Structure(structure.lattice, new_species, structure.frac_coords, coords_are_cartesian=False)

    def substitute_element(
        self,
        structure: Structure,
        from_element: Optional[str] = None,
        to_element: Optional[str] = None,
        allowed_elements: Optional[Sequence[str]] = None,
    ) -> Structure:
        """Substitute one element strictly within `allowed_elements` (only when composition changes are allowed)."""
        present = [el.symbol for el in structure.composition.elements]
        if not present:
            return structure.copy()

        src = from_element if from_element in present else str(self.rng.choice(present))
        if allowed_elements:
            pool = [el for el in allowed_elements if el != src]
        else:
            pool = self._chemically_similar_elements(src)

        if to_element is not None:
            if allowed_elements and to_element not in allowed_elements:
                return structure.copy()
            target_el = to_element
        elif pool:
            target_el = str(self.rng.choice(pool))
        else:
            return self.swap_sites(structure)

        if target_el == src:
            return self.displace_atoms(structure, sigma=0.02)

        modified = structure.copy()
        try:
            modified.replace_species({src: target_el})
        except Exception as exc:
            logger.debug("Element substitution %s->%s skipped: %s", src, target_el, exc)
            return structure.copy()
        return modified

    @staticmethod
    def _chemically_similar_elements(symbol: str) -> List[str]:
        groups = [
            ["Li", "Na", "K", "Rb", "Cs"],
            ["Mg", "Ca", "Sr", "Ba"],
            ["Ti", "Zr", "Hf", "Nb", "Ta"],
            ["Fe", "Co", "Ni", "Mn", "Cr"],
            ["Al", "Ga", "In"],
            ["Si", "Ge", "Sn", "Pb"],
            ["O", "S", "Se"],
            ["F", "Cl", "Br", "I"],
            ["N", "P", "As"],
        ]
        for grp in groups:
            if symbol in grp:
                return [el for el in grp if el != symbol]
        return []
