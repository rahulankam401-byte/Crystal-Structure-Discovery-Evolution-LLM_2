"""Periodic-boundary-aware physical, geometric, and composition validation for crystals."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from pymatgen.core import Composition, Element, Structure


@dataclass
class ValidationResult:
    """Outcome of crystal structure validation checks."""

    is_valid: bool
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    min_distance: float = 0.0
    min_radius_ratio: float = 0.0
    volume_per_atom: float = 0.0
    density: float = 0.0
    formula: str = ""
    elements: List[str] = field(default_factory=list)
    spacegroup_symbol: str = "P1"
    spacegroup_number: int = 1
    composition_match: bool = True
    element_compatible: bool = True
    charge_balanced_heuristic: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "reasons": self.reasons,
            "warnings": self.warnings,
            "min_distance": round(self.min_distance, 4),
            "min_radius_ratio": round(self.min_radius_ratio, 4),
            "volume_per_atom": round(self.volume_per_atom, 4),
            "density": round(self.density, 4),
            "formula": self.formula,
            "elements": self.elements,
            "spacegroup_symbol": self.spacegroup_symbol,
            "spacegroup_number": self.spacegroup_number,
            "composition_match": self.composition_match,
            "element_compatible": self.element_compatible,
            "charge_balanced_heuristic": self.charge_balanced_heuristic,
        }


class CrystalValidator:
    """Validates lattice geometry, periodic interatomic spacing, element compatibility, and composition."""

    NOBLE_GASES = {"He", "Ne", "Ar", "Kr", "Xe", "Rn", "Og"}

    def __init__(
        self,
        min_interatomic_distance: float = 1.15,
        min_radius_ratio: float = 0.52,
        min_volume_per_atom: float = 5.0,
        max_volume_per_atom: float = 120.0,
        min_lattice_length: float = 2.0,
        max_lattice_length: float = 40.0,
        min_angle: float = 30.0,
        max_angle: float = 150.0,
    ) -> None:
        self.min_interatomic_distance = min_interatomic_distance
        self.min_radius_ratio = min_radius_ratio
        self.min_volume_per_atom = min_volume_per_atom
        self.max_volume_per_atom = max_volume_per_atom
        self.min_lattice_length = min_lattice_length
        self.max_lattice_length = max_lattice_length
        self.min_angle = min_angle
        self.max_angle = max_angle

    @staticmethod
    def load_structure(raw_text: str, fmt: Optional[str] = None) -> Structure:
        """Load a pymatgen Structure from CIF, POSCAR, or JSON text."""
        text = raw_text.strip()
        if not text:
            raise ValueError("Empty structure text provided.")
        if fmt == "json" or (fmt is None and text.startswith("{")):
            return Structure.from_dict(json.loads(text))
        if fmt is not None:
            return Structure.from_str(text, fmt=fmt)
        try:
            return Structure.from_str(text, fmt="cif")
        except Exception:
            return Structure.from_str(text, fmt="poscar")

    def validate(
        self,
        structure: Structure,
        allowed_elements: Optional[Sequence[str]] = None,
        expected_formula: Optional[str] = None,
        preserve_stoichiometry: bool = True,
    ) -> ValidationResult:
        """Run periodic-boundary-aware geometric, elemental, and composition checks."""
        reasons: List[str] = []
        warnings: List[str] = []

        if len(structure) == 0:
            return ValidationResult(is_valid=False, reasons=["Structure contains zero sites"])

        # 1. Element & composition checks
        elements = [el.symbol for el in structure.composition.elements]
        formula = structure.composition.reduced_formula
        element_ok = True
        composition_ok = True

        # Reject disordered / partial-occupancy or invalid species
        for site in structure:
            if not site.is_ordered:
                element_ok = False
                reasons.append(f"Disordered site occupancy is not supported: {site.species_string}")
                break
            sym = site.specie.symbol
            if sym in self.NOBLE_GASES and (
                not allowed_elements or sym not in allowed_elements
            ):
                warnings.append(f"Structure contains noble gas element '{sym}'.")

        if allowed_elements:
            allowed_set = {Element(e).symbol for e in allowed_elements}
            unexpected = [el for el in elements if el not in allowed_set]
            if unexpected:
                element_ok = False
                composition_ok = False
                reasons.append(
                    f"Unexpected elements {unexpected}; allowed elements are {sorted(allowed_set)}."
                )

        if expected_formula:
            try:
                expected_comp = Composition(expected_formula)
                if preserve_stoichiometry:
                    same_formula = (
                        structure.composition.reduced_formula == expected_comp.reduced_formula
                        or structure.composition.fractional_composition.almost_equals(
                            expected_comp.fractional_composition,
                            rtol=1e-3,
                            atol=1e-3,
                        )
                    )
                    if not same_formula:
                        composition_ok = False
                        reasons.append(
                            f"Formula mismatch: got {formula}, expected {expected_comp.reduced_formula}."
                        )
                else:
                    expected_elems = {el.symbol for el in expected_comp.elements}
                    if not set(elements).issubset(expected_elems):
                        composition_ok = False
                        reasons.append(
                            f"Elements {elements} outside target system {sorted(expected_elems)}."
                        )
            except Exception as exc:
                warnings.append(f"Could not parse expected_formula '{expected_formula}': {exc}")

        # 1b. Coordinate finiteness check
        coords = np.asarray(structure.frac_coords, dtype=float)
        if coords.size == 0 or not np.all(np.isfinite(coords)):
            reasons.append("Invalid atomic fractional coordinates (empty or non-finite).")

        # 2. Lattice validation (lengths, angles, volume/determinant)
        a, b, c = structure.lattice.abc
        alpha, beta, gamma = structure.lattice.angles
        for name, val in (("a", a), ("b", b), ("c", c)):
            if not np.isfinite(val) or val < self.min_lattice_length or val > self.max_lattice_length:
                reasons.append(
                    f"Lattice parameter {name}={val:.2f} A out of bounds [{self.min_lattice_length}, {self.max_lattice_length}]"
                )
        for name, ang in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
            if not np.isfinite(ang) or ang < self.min_angle or ang > self.max_angle:
                reasons.append(
                    f"Lattice angle {name}={ang:.2f} deg out of bounds [{self.min_angle}, {self.max_angle}]"
                )

        det = float(np.linalg.det(structure.lattice.matrix))
        if not np.isfinite(det) or abs(det) < 1e-3:
            reasons.append("Degenerate lattice matrix (near-zero determinant).")

        vol_per_atom = float(structure.volume / max(1, len(structure)))
        if (
            not np.isfinite(vol_per_atom)
            or vol_per_atom < self.min_volume_per_atom
            or vol_per_atom > self.max_volume_per_atom
        ):
            reasons.append(
                f"Volume per atom {vol_per_atom:.2f} A^3 outside [{self.min_volume_per_atom}, {self.max_volume_per_atom}]"
            )

        # 3. Periodic-boundary-aware interatomic distance & radius-ratio checks
        min_dist, min_ratio = self._compute_periodic_distances(structure)
        if min_dist < self.min_interatomic_distance:
            reasons.append(
                f"Interatomic collision: min periodic distance {min_dist:.3f} A < {self.min_interatomic_distance:.3f} A"
            )
        if min_ratio < self.min_radius_ratio:
            reasons.append(
                f"Severe atomic overlap: min distance/radius_sum ratio {min_ratio:.3f} < {self.min_radius_ratio:.3f}"
            )

        # 4. Spacegroup detection
        sg_symbol, sg_number = ("P1", 1)
        try:
            sg_symbol, sg_number = structure.get_space_group_info(symprec=0.1)
        except Exception:
            pass

        charge_ok = self._check_charge_balance(structure)
        nonmetals_only = len(elements) >= 2 and all(
            not Element(s).is_metal and not Element(s).is_metalloid for s in elements
        )
        if nonmetals_only and not charge_ok:
            reasons.append(
                f"Chemically invalid stoichiometry for periodic inorganic solid: non-metal composition {formula} has no charge-balanced oxidation state assignment."
            )
        elif nonmetals_only:
            try:
                if len(structure.composition.oxi_state_guesses(max_sites=-1)) == 0:
                    warnings.append(
                        f"Non-metal composition {formula} requires uncommon oxidation states in Pymatgen."
                    )
            except Exception:
                pass

        return ValidationResult(
            is_valid=len(reasons) == 0,
            reasons=reasons,
            warnings=warnings,
            min_distance=min_dist,
            min_radius_ratio=min_ratio,
            volume_per_atom=vol_per_atom,
            density=float(structure.density) if np.isfinite(structure.density) else 0.0,
            formula=formula,
            elements=elements,
            spacegroup_symbol=sg_symbol,
            spacegroup_number=int(sg_number),
            composition_match=composition_ok,
            element_compatible=element_ok,
            charge_balanced_heuristic=charge_ok,
        )

    @staticmethod
    def _compute_periodic_distances(structure: Structure) -> tuple[float, float]:
        """Compute minimum periodic distance and minimum d/(r_i + r_j) across unit cell boundaries."""
        n = len(structure)
        radii = [
            float(getattr(site.specie, "atomic_radius", None) or 1.25)
            for site in structure
        ]

        # Check periodic self-images across lattice vectors a, b, c (and face/body diagonals)
        lattice_min = float(min(structure.lattice.abc))
        min_dist = lattice_min
        min_ratio = min(lattice_min / max(0.5, 2.0 * r) for r in radii)

        if n > 1:
            # pymatgen distance_matrix already applies periodic minimum image convention
            dist_matrix = structure.distance_matrix
            for i in range(n):
                for j in range(i + 1, n):
                    d = float(dist_matrix[i, j])
                    if d < min_dist:
                        min_dist = d
                    ratio = d / max(0.5, radii[i] + radii[j])
                    if ratio < min_ratio:
                        min_ratio = ratio

        return float(min_dist), float(min_ratio)

    @staticmethod
    def _check_charge_balance(structure: Structure) -> bool:
        elements = structure.composition.elements
        if len(elements) <= 1:
            return True
        try:
            guesses = structure.composition.oxi_state_guesses(max_sites=-1)
            if len(guesses) > 0:
                return True
            all_guesses = structure.composition.oxi_state_guesses(all_oxi_states=True, max_sites=-1)
            return len(all_guesses) > 0
        except Exception:
            return True
