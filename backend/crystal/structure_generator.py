"""Generate composition-constrained candidate crystal structures via references, space-group prototypes, and periodic packing."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from pymatgen.core import Composition, Element, Lattice, Structure

from backend.config import settings
from backend.crystal.validation import CrystalValidator
from backend.data.dataset_loader import DatasetEntry
from backend.utils.helpers import parse_target_elements, structure_fingerprint_id

logger = logging.getLogger(__name__)


@dataclass
class GenerationReport:
    """Telemetry-rich output of initial candidate generation without duplicate padding."""

    structures: List[Structure] = field(default_factory=list)
    attempted_count: int = 0
    generated_count: int = 0
    duplicate_skipped_count: int = 0
    failed_attempts: List[str] = field(default_factory=list)
    strategies_applied: List[str] = field(default_factory=list)
    strategy_used: str = "de_novo_composition_constrained_prototype_synthesis"


class CrystalStructureGenerator:
    """Generates composition-consistent initial crystal structures via references and documented prototypes."""

    def __init__(
        self,
        generated_dir: Optional[Path] = None,
        seed: Optional[int] = None,
        validator: Optional[CrystalValidator] = None,
    ) -> None:
        self.generated_dir = Path(generated_dir or settings.generated_dir)
        self.generated_dir.mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng(seed if seed is not None else settings.random_seed)
        self.validator = validator or CrystalValidator()

    def generate_candidates(
        self,
        target_formula: str,
        references: Sequence[DatasetEntry],
        num_candidates: int = 8,
        elements_query: Optional[str] = None,
        uploaded_structure: Optional[Structure] = None,
    ) -> List[Structure]:
        """Generate up to `num_candidates` validated unique structures respecting requested elements/formula."""
        report = self.generate_initial_population(
            target_formula=target_formula,
            references=references,
            num_candidates=num_candidates,
            elements_query=elements_query,
            uploaded_structure=uploaded_structure,
            validate_inside=True,
        )
        return report.structures

    def generate_initial_population(
        self,
        target_formula: str,
        references: Sequence[DatasetEntry],
        num_candidates: int = 8,
        elements_query: Optional[str] = None,
        uploaded_structure: Optional[Structure] = None,
        validate_inside: bool = False,
    ) -> GenerationReport:
        """Build distinct initial candidates with full attempt/failure tracking and zero duplicate padding."""
        raw_query = (target_formula or elements_query or "").strip()
        target_elements = parse_target_elements(elements_query or raw_query)
        if not target_elements:
            raise ValueError(f"Could not parse target elements from '{raw_query}'")

        explicit_comp: Optional[Composition] = None
        if target_formula and "-" not in target_formula and "," not in target_formula and " " not in target_formula:
            try:
                explicit_comp = Composition(target_formula)
            except Exception:
                explicit_comp = None

        candidates: List[Structure] = []
        seen_fps: set[str] = set()
        attempted = 0
        duplicate_skipped = 0
        failed_attempts: List[str] = []
        strategies_applied: List[str] = []

        def _record_strategy(name: str) -> None:
            if name not in strategies_applied:
                strategies_applied.append(name)

        def _try_add(struct: Optional[Structure], label: str) -> bool:
            nonlocal attempted, duplicate_skipped
            attempted += 1
            if struct is None:
                failed_attempts.append(f"{label}: returned None")
                return False
            fp = structure_fingerprint_id(struct)
            if fp in seen_fps:
                duplicate_skipped += 1
                return False
            if validate_inside:
                res = self.validator.validate(
                    struct,
                    allowed_elements=target_elements,
                    expected_formula=explicit_comp.reduced_formula if explicit_comp else None,
                    preserve_stoichiometry=explicit_comp is not None,
                )
                if not res.is_valid:
                    failed_attempts.append(f"{label}: {'; '.join(res.reasons[:2])}")
                    return False
            seen_fps.add(fp)
            candidates.append(struct)
            return True

        # 0. Uploaded reference CIF takes priority if element-compatible
        if uploaded_structure is not None:
            _record_strategy("uploaded_cif_seed")
            up_elems = {el.symbol for el in uploaded_structure.composition.elements}
            if up_elems.issubset(set(target_elements)) and (
                explicit_comp is None
                or uploaded_structure.composition.reduced_formula == explicit_comp.reduced_formula
            ):
                _try_add(uploaded_structure.copy(), "uploaded_cif")
            else:
                adapted = self.substitute_from_template(
                    template=uploaded_structure,
                    target_elements=target_elements,
                    target_comp=explicit_comp,
                )
                _try_add(adapted, "uploaded_cif_adapted")

        # 1. Compatible dataset references (exact or subset substitution)
        ref_limit = num_candidates
        if explicit_comp is None and len(target_elements) >= 2 and references:
            has_full_match = any(
                set(target_elements).issubset({el.symbol for el in r.structure.composition.elements})
                for r in references
            )
            if not has_full_match:
                ref_limit = max(1, num_candidates // 2)

        for idx, ref in enumerate(references):
            if len(candidates) >= ref_limit:
                break
            _record_strategy("dataset_reference_adaptation")
            ref_elems = {el.symbol for el in ref.structure.composition.elements}
            if ref_elems.issubset(set(target_elements)) and (
                explicit_comp is None
                or ref.structure.composition.reduced_formula == explicit_comp.reduced_formula
            ):
                _try_add(ref.structure.copy(), f"ref_{ref.material_id}")
                continue
            substituted = self.substitute_from_template(
                template=ref.structure,
                target_elements=target_elements,
                target_comp=explicit_comp,
            )
            _try_add(substituted, f"ref_substituted_{ref.material_id}_{idx}")

        # 2. If exact references exist but fewer unique templates than requested, generate distinct strained variants
        ref_seed_count = len(candidates)
        if references and ref_seed_count > 0 and len(candidates) < num_candidates:
            _record_strategy("reference_symmetry_perturbation")
            for p_idx in range(num_candidates * 2):
                if len(candidates) >= num_candidates:
                    break
                base = candidates[p_idx % ref_seed_count].copy()
                perturbed = self._random_lattice_and_site_jitter(base, strain_std=0.04, disp_std=0.025)
                _try_add(perturbed, f"ref_perturbed_{p_idx}")

        # 3. Documented De Novo Multi-Strategy Prototype & Packing Generator
        variant_comps = self._build_stoichiometry_variants(target_elements, explicit_comp)

        # 3a. Try documented spacegroup Wyckoff prototypes when composition matches standard structure families
        if len(candidates) < num_candidates:
            for sg_idx, sg_cand in enumerate(
                self._generate_spacegroup_prototypes(target_elements, explicit_comp, variant_comps)
            ):
                if len(candidates) >= num_candidates:
                    break
                _record_strategy("spacegroup_wyckoff_prototype")
                _try_add(sg_cand, f"spacegroup_proto_{sg_idx}")

        # 3b. Distinct Bravais crystal-system packing + electronegativity sublattice + periodic pair-repulsion relaxation
        max_attempts = max(num_candidates * 4, 16)
        proto_attempt = 0
        while len(candidates) < num_candidates and proto_attempt < max_attempts:
            comp_choice = variant_comps[proto_attempt % len(variant_comps)]
            _record_strategy("bravais_electronegativity_repulsion_packing")
            try:
                proto = self.synthesize_prototype(
                    target_elements=target_elements,
                    target_comp=comp_choice,
                    variant=proto_attempt,
                )
                _try_add(proto, f"de_novo_pack_{proto_attempt}")
            except Exception as exc:
                attempted += 1
                failed_attempts.append(f"de_novo_pack_{proto_attempt}: {exc}")
            proto_attempt += 1

        primary_strategy = (
            "reference_seed_adaptation_and_evolution"
            if references
            else "spacegroup_and_repulsion_de_novo_generation"
        )
        return GenerationReport(
            structures=candidates[:num_candidates],
            attempted_count=attempted,
            generated_count=len(candidates[:num_candidates]),
            duplicate_skipped_count=duplicate_skipped,
            failed_attempts=failed_attempts[:12],
            strategies_applied=strategies_applied,
            strategy_used=primary_strategy,
        )

    def _build_stoichiometry_variants(
        self,
        target_elements: List[str],
        explicit_comp: Optional[Composition],
    ) -> List[Composition]:
        if explicit_comp is not None:
            return [explicit_comp]
        if len(target_elements) == 1:
            return [Composition({target_elements[0]: 2}), Composition({target_elements[0]: 4})]
        if len(target_elements) == 2:
            a, b = target_elements
            return [
                Composition({a: 1, b: 1}),
                Composition({a: 1, b: 2}),
                Composition({a: 2, b: 1}),
                Composition({a: 2, b: 3}),
            ]
        if len(target_elements) == 3:
            a, b, c = target_elements
            return [
                Composition({a: 1, b: 1, c: 2}),
                Composition({a: 1, b: 1, c: 3}),
                Composition({a: 2, b: 1, c: 3}),
                Composition({a: 1, b: 2, c: 4}),
            ]
        if len(target_elements) == 4:
            a, b, c, d = target_elements
            return [
                Composition({a: 1, b: 1, c: 1, d: 1}),
                Composition({a: 1, b: 1, c: 1, d: 3}),
                Composition({a: 2, b: 1, c: 1, d: 4}),
            ]
        return [Composition({el: 1 for el in target_elements})]

    def _generate_spacegroup_prototypes(
        self,
        target_elements: List[str],
        explicit_comp: Optional[Composition],
        variant_comps: List[Composition],
    ) -> List[Structure]:
        """Construct standard Wyckoff crystal prototypes via pymatgen Structure.from_spacegroup."""
        out: List[Structure] = []
        comps_to_try = [explicit_comp] if explicit_comp is not None else variant_comps[:2]
        for comp in comps_to_try:
            if comp is None:
                continue
            red = comp.reduced_composition
            items = sorted(red.items(), key=lambda pair: self._electronegativity(pair[0].symbol))
            els = [el.symbol for el, _ in items]
            cnts = [int(round(float(amt))) for _, amt in items]
            total = sum(cnts)
            radii = [self._safe_atomic_radius(s) for s in els]
            scale_a = max(3.6, float(np.mean(radii)) * 2.5 * (max(2, total) ** (1.0 / 3.0)))

            specs = []
            if len(els) == 1:
                specs.extend([
                    (229, Lattice.cubic(scale_a * 0.9), els, [[0, 0, 0]]),  # BCC
                    (225, Lattice.cubic(scale_a * 1.1), els, [[0, 0, 0]]),  # FCC
                    (227, Lattice.cubic(scale_a * 1.25), els, [[0.125, 0.125, 0.125]]),  # Diamond
                    (194, Lattice.hexagonal(scale_a * 0.72, scale_a * 1.18), els, [[1/3, 2/3, 0.25]]),  # HCP
                ])
            elif len(els) == 2 and cnts == [1, 1]:
                specs.extend([
                    (225, Lattice.cubic(scale_a * 1.25), els, [[0, 0, 0], [0.5, 0.5, 0.5]]),  # Rock-salt
                    (221, Lattice.cubic(scale_a * 0.92), els, [[0, 0, 0], [0.5, 0.5, 0.5]]),  # CsCl
                    (216, Lattice.cubic(scale_a * 1.22), els, [[0, 0, 0], [0.25, 0.25, 0.25]]),  # Zincblende
                    (186, Lattice.hexagonal(scale_a * 0.85, scale_a * 1.38), els, [[1/3, 2/3, 0], [1/3, 2/3, 0.375]]),  # Wurtzite
                ])
            elif len(els) == 2 and cnts == [1, 2]:
                specs.extend([
                    (225, Lattice.cubic(scale_a * 1.32), els, [[0, 0, 0], [0.25, 0.25, 0.25]]),  # Fluorite
                    (136, Lattice.tetragonal(scale_a * 1.05, scale_a * 0.72), els, [[0, 0, 0], [0.305, 0.305, 0]]),  # Rutile
                    (164, Lattice.hexagonal(scale_a * 0.78, scale_a * 1.32), els, [[0, 0, 0], [1/3, 2/3, 0.25]]),  # Layered CdI2
                    (58, Lattice.orthorhombic(scale_a * 1.18, scale_a * 1.22, scale_a * 0.85), els, [[0, 0, 0], [0.275, 0.325, 0]]),  # CaCl2-type Pnnm
                ])
            elif len(els) == 2 and cnts == [2, 3]:
                specs.extend([
                    (167, Lattice.hexagonal(scale_a * 0.92, scale_a * 2.25), els, [[0, 0, 0.35], [0.305, 0, 0.25]]),  # Corundum
                ])
            elif len(els) == 3 and cnts == [1, 1, 2]:
                specs.extend([
                    (166, Lattice.hexagonal(scale_a * 0.68, scale_a * 2.55), els, [[0, 0, 0], [0, 0, 0.5], [0, 0, 0.24]]),  # Delafossite R-3m
                    (123, Lattice.tetragonal(scale_a * 0.76, scale_a * 1.35), els, [[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.26]]),  # Layered P4/mmm
                    (139, Lattice.tetragonal(scale_a * 0.78, scale_a * 2.15), els, [[0, 0, 0], [0, 0, 0.5], [0, 0, 0.24]]),
                ])
            elif len(els) == 3 and cnts == [1, 1, 3]:
                specs.extend([
                    (221, Lattice.cubic(scale_a * 0.82), els, [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0]]),  # Perovskite Pm-3m
                    (123, Lattice.tetragonal(scale_a * 0.81, scale_a * 0.86), els, [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0.5]]),
                    (99, Lattice.tetragonal(scale_a * 0.82, scale_a * 0.84), els, [[0, 0, 0], [0.5, 0.5, 0.48], [0.5, 0, 0.5]]),
                ])
            elif len(els) == 3 and cnts == [1, 2, 4]:
                # Multi-atom ternary like S1 Cl2 O4 (SO4Cl2) or AB2O4 spinel/orthorhombic motifs
                # Try Pmm2 (25) / P2/m (10) / P1 Wyckoff orbit templates preserving exact stoichiometry
                specs.extend([
                    (
                        123,  # P4/mmm: 1a (0,0,0), 2f (0,0.5,0)/(0.5,0,0), 4i (0,0.5,0.28)
                        Lattice.tetragonal(scale_a * 1.18, scale_a * 1.35),
                        els,
                        [[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.5, 0.28]],
                    ),
                    (
                        47,  # Pmmm: 1a, 2k, 4u/x
                        Lattice.orthorhombic(scale_a * 1.15, scale_a * 1.25, scale_a * 1.42),
                        els,
                        [[0.0, 0.0, 0.0], [0.5, 0.25, 0.5], [0.22, 0.5, 0.25]],
                    ),
                ])

            for sg, lat, sp, coords in specs:
                try:
                    s = Structure.from_spacegroup(sg, lat, sp, coords)
                    if s.composition.reduced_formula == red.reduced_formula and len(s) <= 40:
                        relaxed = self._relax_periodic_repulsion(s, n_iters=30)
                        out.append(relaxed)
                except Exception:
                    continue
        return out

    def substitute_from_template(
        self,
        template: Structure,
        target_elements: List[str],
        target_comp: Optional[Composition] = None,
    ) -> Optional[Structure]:
        """Map template element species onto target elements and rescale lattice by atomic radii."""
        struct = template.copy()
        template_elements = [el.symbol for el in struct.composition.elements]
        if not template_elements:
            return None

        src_sorted = sorted(template_elements, key=self._electronegativity)
        tgt_sorted = sorted(target_elements, key=self._electronegativity)

        mapping: Dict[str, str] = {}
        for idx, src_el in enumerate(src_sorted):
            mapping[src_el] = tgt_sorted[idx % len(tgt_sorted)]

        try:
            struct.replace_species(mapping)
        except Exception as exc:
            logger.debug("Species replacement failed (%s)", exc)
            return None

        if target_comp is not None and struct.composition.reduced_formula != target_comp.reduced_formula:
            struct = self._rebalance_species(struct, target_comp)

        scale_factor = self._estimate_radius_scale(src_sorted, tgt_sorted)
        if 0.65 <= scale_factor <= 1.55:
            new_lattice = Lattice(struct.lattice.matrix * scale_factor)
            struct = Structure(
                new_lattice,
                struct.species,
                struct.frac_coords,
                coords_are_cartesian=False,
            )

        return struct

    def synthesize_prototype(
        self,
        target_elements: List[str],
        target_comp: Optional[Composition] = None,
        variant: int = 0,
    ) -> Structure:
        """Construct a symmetry-varied, electronegativity-ordered, collision-relaxed crystal cell."""
        species_raw: List[str] = []
        if target_comp is not None:
            int_formula, _ = target_comp.get_integer_formula_and_factor()
            int_comp = Composition(int_formula)
            for el, amt in int_comp.items():
                species_raw.extend([el.symbol] * max(1, int(round(float(amt)))))
        else:
            species_raw = list(target_elements)

        if len(species_raw) == 1:
            species_raw = species_raw * 2

        # Interleave electropositive & electronegative species rather than clustering same element atoms together
        species_list = self._interleave_by_electronegativity(species_raw)
        n_atoms = len(species_list)

        radii = [self._safe_atomic_radius(s) for s in species_list]
        # Target physically realistic volume per atom using sum of atomic hard-sphere volumes / packing factor
        sphere_vol = float(sum((4.0 / 3.0) * np.pi * (r ** 3) for r in radii))
        nonmetal_frac = sum(
            1 for s in species_list if not Element(s).is_metal and not Element(s).is_metalloid
        ) / max(1, n_atoms)
        base_packing = 0.24 if nonmetal_frac >= 0.6 else 0.34
        packing = base_packing + 0.03 * (variant % 3) - 0.02 * ((variant // 3) % 2)
        target_vol = max(n_atoms * 14.0, sphere_vol / max(0.16, packing))
        a = target_vol ** (1.0 / 3.0)

        # Rotate cleanly across 6 distinct Bravais crystal systems
        system_idx = variant % 6
        if system_idx == 0:
            lattice = Lattice.cubic(a)
        elif system_idx == 1:
            c_ratio = 1.18 + 0.06 * (variant % 3)
            a_tet = (target_vol / c_ratio) ** (1.0 / 3.0)
            lattice = Lattice.tetragonal(a_tet, a_tet * c_ratio)
        elif system_idx == 2:
            a_o = a * 0.88
            b_o = a * 1.04
            c_o = target_vol / (a_o * b_o)
            lattice = Lattice.orthorhombic(a_o, b_o, c_o)
        elif system_idx == 3:
            c_ratio = 1.38
            sin120 = np.sin(np.deg2rad(120.0))
            a_hex = (target_vol / (c_ratio * sin120)) ** (1.0 / 3.0)
            lattice = Lattice.hexagonal(a_hex, a_hex * c_ratio)
        elif system_idx == 4:
            beta = 102.0 + 4.0 * (variant % 3)
            sin_b = np.sin(np.deg2rad(beta))
            a_m = a * 0.94
            b_m = a * 1.02
            c_m = target_vol / (a_m * b_m * sin_b)
            lattice = Lattice.monoclinic(a_m, b_m, c_m, beta)
        else:
            alpha = 84.0 + 3.0 * (variant % 3)
            beta = 96.0 + 3.0 * ((variant + 1) % 3)
            gamma = 92.0 + 4.0 * ((variant + 2) % 3)
            unit_tri = Lattice.from_parameters(1.0, 1.08, 1.14, alpha, beta, gamma)
            scale = (target_vol / max(1e-4, unit_tri.volume)) ** (1.0 / 3.0)
            lattice = Lattice.from_parameters(scale, 1.08 * scale, 1.14 * scale, alpha, beta, gamma)

        # Ensure shortest lattice vector satisfies periodic self-image separation >= 2.2 * max radius
        min_req_edge = max(3.0, 2.25 * max(radii))
        a_l, b_l, c_l = lattice.abc
        if min(a_l, b_l, c_l) < min_req_edge:
            factor = min_req_edge / max(0.5, min(a_l, b_l, c_l))
            lattice = Lattice(lattice.matrix * factor)

        coords = self._well_spaced_coords(n_atoms, variant)
        raw_struct = Structure(lattice, species_list, coords, coords_are_cartesian=False)
        return self._relax_periodic_repulsion(raw_struct, n_iters=60)

    def _relax_periodic_repulsion(self, structure: Structure, n_iters: int = 50) -> Structure:
        """Relax fractional coordinates with soft-sphere periodic pair repulsion to eliminate atomic overlap."""
        n = len(structure)
        if n <= 1:
            return structure

        radii = np.array([self._safe_atomic_radius(s.specie.symbol) for s in structure], dtype=float)
        lat = structure.lattice
        M = lat.matrix
        try:
            M_inv = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            return structure

        frac = np.mod(np.array(structure.frac_coords, dtype=float), 1.0)
        # Include 27 periodic image shifts so skewed monoclinic/hexagonal cells get exact minimum distances
        shifts = np.array(
            [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
            dtype=float,
        )  # (27, 3)

        target_d = np.maximum(1.52, 0.78 * (radii[:, None] + radii[None, :]))
        np.fill_diagonal(target_d, 0.0)

        for step in range(n_iters):
            max_push = 0.0
            disp_cart = np.zeros((n, 3), dtype=float)
            for i in range(n):
                for j in range(i + 1, n):
                    df0 = frac[i] - frac[j]
                    df0 -= np.round(df0)
                    cand_df = df0[None, :] + shifts  # (27, 3)
                    cand_dr = cand_df @ M            # (27, 3)
                    dists = np.linalg.norm(cand_dr, axis=1)
                    best_k = int(np.argmin(dists))
                    d = float(dists[best_k])
                    req = float(target_d[i, j])
                    if d < req:
                        if d < 1e-4:
                            dir_vec = self.rng.normal(size=3)
                            dir_vec /= max(1e-6, float(np.linalg.norm(dir_vec)))
                        else:
                            dir_vec = cand_dr[best_k] / d
                        mag = 0.35 * (req - d)
                        push = dir_vec * mag
                        disp_cart[i] += push
                        disp_cart[j] -= push
                        if mag > max_push:
                            max_push = mag

            if max_push < 1e-3:
                break
            frac = np.mod(frac + (disp_cart @ M_inv), 1.0)

        # If cell is still too tight for all atoms, expand lattice gently once
        min_d, min_ratio = CrystalValidator._compute_periodic_distances(
            Structure(lat, structure.species, frac, coords_are_cartesian=False)
        )
        if min_d < 1.25 or min_ratio < 0.56:
            scale = min(1.35, max(1.28 / max(0.4, min_d), 0.60 / max(0.3, min_ratio)))
            lat = Lattice(lat.matrix * scale)

        return Structure(lat, structure.species, frac, coords_are_cartesian=False)

    def _rebalance_species(self, struct: Structure, target_comp: Composition) -> Structure:
        int_formula, _ = target_comp.get_integer_formula_and_factor()
        int_comp = Composition(int_formula)
        desired_species: List[str] = []
        for el, amt in int_comp.items():
            desired_species.extend([el.symbol] * max(1, int(round(float(amt)))))

        if len(desired_species) == len(struct):
            return Structure(struct.lattice, desired_species, struct.frac_coords, coords_are_cartesian=False)

        return self.synthesize_prototype(
            [el.symbol for el in int_comp.elements],
            target_comp=target_comp,
            variant=0,
        )

    @staticmethod
    def _electronegativity(sym: str) -> float:
        val = Element(sym).X
        return float(val) if val is not None and not np.isnan(val) else 1.8

    @classmethod
    def _interleave_by_electronegativity(cls, species: List[str]) -> List[str]:
        """Alternate low- and high-electronegativity atoms so cations and anions interpenetrate sublattices."""
        ordered = sorted(species, key=cls._electronegativity)
        res: List[str] = []
        lo, hi = 0, len(ordered) - 1
        take_lo = True
        while lo <= hi:
            if take_lo:
                res.append(ordered[lo])
                lo += 1
            else:
                res.append(ordered[hi])
                hi -= 1
            take_lo = not take_lo
        return res

    @staticmethod
    def _safe_atomic_radius(symbol: str) -> float:
        r = Element(symbol).atomic_radius
        if r is None or not np.isfinite(float(r)):
            return 1.45
        return float(r)

    @staticmethod
    def _estimate_radius_scale(src_elements: List[str], tgt_elements: List[str]) -> float:
        src_r = [CrystalStructureGenerator._safe_atomic_radius(s) for s in src_elements]
        tgt_r = [CrystalStructureGenerator._safe_atomic_radius(s) for s in tgt_elements]
        return float(np.mean(tgt_r) / max(0.5, np.mean(src_r)))

    def _well_spaced_coords(self, n_atoms: int, variant: int) -> np.ndarray:
        """Generate sub-lattice / low-discrepancy fractional coordinates staggered across variants."""
        grid_n = int(np.ceil(n_atoms ** (1.0 / 3.0)))
        points: List[List[float]] = []
        shift_x = (0.17 * variant) % 1.0
        shift_y = (0.29 * variant) % 1.0
        shift_z = (0.41 * variant) % 1.0
        for ix in range(grid_n):
            for iy in range(grid_n):
                for iz in range(grid_n):
                    if len(points) < n_atoms:
                        pt = [
                            ((ix + 0.5) / grid_n + shift_x) % 1.0,
                            ((iy + 0.5) / grid_n + shift_y) % 1.0,
                            ((iz + 0.5) / grid_n + shift_z) % 1.0,
                        ]
                        points.append(pt)
        arr = np.array(points, dtype=float)
        jitter = self.rng.normal(0.0, 0.03, size=arr.shape)
        return np.mod(arr + jitter, 1.0)

    def _random_lattice_and_site_jitter(
        self, structure: Structure, strain_std: float = 0.03, disp_std: float = 0.02
    ) -> Structure:
        strain = np.eye(3) + self.rng.normal(0.0, strain_std, size=(3, 3))
        strain = 0.5 * (strain + strain.T)
        new_matrix = structure.lattice.matrix @ strain
        new_lattice = Lattice(new_matrix)
        new_coords = np.mod(
            structure.frac_coords + self.rng.normal(0.0, disp_std, size=structure.frac_coords.shape),
            1.0,
        )
        return Structure(new_lattice, structure.species, new_coords, coords_are_cartesian=False)
