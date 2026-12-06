"""Preprocessing utilities for crystal structures, duplicate detection, and provenance-preserving filtering."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pymatgen.core import Composition, Structure

from backend.config import settings
from backend.data.dataset_loader import DatasetEntry
from backend.utils.helpers import parse_target_elements, safe_json_dump, structure_fingerprint_id

logger = logging.getLogger(__name__)


class StructurePreprocessor:
    """Standardizes crystal structures, extracts descriptors, and detects duplicates."""

    def __init__(self, processed_dir: Optional[Path] = None) -> None:
        self.processed_dir = Path(processed_dir or settings.processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def normalize_structure(
        self,
        structure: Structure,
        to_primitive: bool = False,
        sort_sites: bool = True,
    ) -> Structure:
        """Return a cleaned copy of a crystal structure with wrapped fractional coordinates in [0, 1)."""
        cleaned = structure.copy()
        if to_primitive:
            try:
                cleaned = cleaned.get_primitive_structure()
            except Exception as exc:
                logger.debug("Primitive reduction skipped: %s", exc)
        wrapped = np.mod(cleaned.frac_coords, 1.0)
        for idx, site in enumerate(cleaned):
            cleaned.replace(idx, site.species, wrapped[idx], coords_are_cartesian=False)
        if sort_sites:
            cleaned = cleaned.get_sorted_structure()
        return cleaned

    def extract_features(self, structure: Structure) -> Dict[str, Any]:
        """Compute crystallographic and compositional descriptors directly from Structure."""
        comp = structure.composition
        elements = [el.symbol for el in comp.elements]
        electronegs = [
            float(el.X) if el.X is not None and not np.isnan(el.X) else None
            for el in comp.elements
        ]
        valid_en = [x for x in electronegs if x is not None]
        atomic_masses = [float(el.atomic_mass) for el in comp.elements]
        lattice = structure.lattice
        volume_per_atom = structure.volume / max(1, len(structure))

        sg_symbol, sg_number = ("P1", 1)
        try:
            sg_symbol, sg_number = structure.get_space_group_info(symprec=0.1)
        except Exception:
            pass

        return {
            "formula": comp.reduced_formula,
            "full_formula": comp.formula,
            "num_elements": len(elements),
            "elements": elements,
            "atom_count": len(structure),
            "num_sites": len(structure),
            "volume": float(structure.volume),
            "volume_per_atom": float(volume_per_atom),
            "density": float(structure.density),
            "a": float(lattice.a),
            "b": float(lattice.b),
            "c": float(lattice.c),
            "alpha": float(lattice.alpha),
            "beta": float(lattice.beta),
            "gamma": float(lattice.gamma),
            "mean_electronegativity": float(np.mean(valid_en)) if valid_en else None,
            "std_electronegativity": float(np.std(valid_en)) if valid_en else None,
            "mean_atomic_mass": float(np.mean(atomic_masses)) if atomic_masses else None,
            "spacegroup_symbol": sg_symbol,
            "spacegroup_number": int(sg_number),
        }

    def detect_duplicates(
        self, entries: Sequence[DatasetEntry]
    ) -> Dict[str, Any]:
        """Identify duplicate crystal structures and duplicate reduced compositions."""
        seen_fp: Dict[str, str] = {}
        seen_formula: Dict[str, List[str]] = {}
        duplicate_structure_ids: List[Tuple[str, str]] = []

        for entry in entries:
            fp = structure_fingerprint_id(entry.structure)
            if fp in seen_fp:
                duplicate_structure_ids.append((entry.material_id, seen_fp[fp]))
            else:
                seen_fp[fp] = entry.material_id

            formula = entry.structure.composition.reduced_formula
            seen_formula.setdefault(formula, []).append(entry.material_id)

        duplicate_compositions = {
            f: ids for f, ids in seen_formula.items() if len(ids) > 1
        }
        return {
            "total_entries": len(entries),
            "unique_structures": len(seen_fp),
            "duplicate_structure_count": len(duplicate_structure_ids),
            "duplicate_structure_pairs": duplicate_structure_ids,
            "unique_compositions": len(seen_formula),
            "duplicate_composition_count": sum(
                len(ids) - 1 for ids in duplicate_compositions.values()
            ),
            "duplicate_compositions": duplicate_compositions,
        }

    def filter_entries(
        self,
        entries: Sequence[DatasetEntry],
        elements_query: Optional[str] = None,
        exact_formula: Optional[str] = None,
        max_atoms: Optional[int] = None,
    ) -> List[DatasetEntry]:
        """Filter entries by chemical system or formula while preserving provenance."""
        allowed = set(parse_target_elements(elements_query)) if elements_query else None
        target_reduced: Optional[str] = None
        if exact_formula:
            try:
                target_reduced = Composition(exact_formula).reduced_formula
            except Exception:
                target_reduced = exact_formula.strip()

        filtered: List[DatasetEntry] = []
        for entry in entries:
            if max_atoms is not None and len(entry.structure) > max_atoms:
                continue
            entry_elems = {el.symbol for el in entry.structure.composition.elements}
            if allowed and not entry_elems.issubset(allowed):
                continue
            if target_reduced and entry.structure.composition.reduced_formula != target_reduced:
                continue
            filtered.append(entry)
        return filtered

    def preprocess_entries(
        self,
        entries: List[DatasetEntry],
        deduplicate_structures: bool = False,
        save_name: Optional[str] = None,
    ) -> List[DatasetEntry]:
        """Normalize all structures in a list of DatasetEntry items."""
        processed: List[DatasetEntry] = []
        serialized_summary: List[Dict[str, Any]] = []
        seen_fps: set[str] = set()

        for entry in entries:
            norm_struct = self.normalize_structure(entry.structure)
            fp = structure_fingerprint_id(norm_struct)
            if deduplicate_structures and fp in seen_fps:
                continue
            seen_fps.add(fp)

            feats = self.extract_features(norm_struct)
            new_entry = DatasetEntry(
                material_id=entry.material_id,
                formula=entry.formula,
                structure=norm_struct,
                dataset_name=entry.dataset_name,
                split=entry.split,
                formation_energy_per_atom=entry.formation_energy_per_atom,
                e_above_hull=entry.e_above_hull,
                band_gap=entry.band_gap,
                energy_per_atom=entry.energy_per_atom,
                total_energy=entry.total_energy,
                spacegroup_number=feats["spacegroup_number"],
                metadata={
                    **entry.metadata,
                    "provenance": f"{entry.dataset_name}:{entry.split}:{entry.material_id}",
                    "structure_fingerprint": fp,
                    "features": feats,
                },
            )
            processed.append(new_entry)
            serialized_summary.append(
                {**new_entry.to_summary_dict(), "features": feats}
            )

        if save_name:
            out_path = self.processed_dir / f"{save_name}.json"
            safe_json_dump(serialized_summary, out_path)
            logger.info("Saved preprocessed summary to %s", out_path)

        return processed
