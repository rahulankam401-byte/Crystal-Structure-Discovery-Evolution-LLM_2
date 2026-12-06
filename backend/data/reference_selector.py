"""Reference crystal selector for seeding generation and evolution."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from pymatgen.core import Composition

from backend.config import settings
from backend.data.dataset_loader import DatasetEntry
from backend.utils.helpers import parse_elements_detailed, parse_target_elements, sanitize_filename

logger = logging.getLogger(__name__)


class ReferenceSelector:
    """Selects chemically and structurally compatible reference templates."""

    def __init__(self, reference_dir: Optional[Path] = None) -> None:
        self.reference_dir = Path(reference_dir or settings.reference_dir)
        self.reference_dir.mkdir(parents=True, exist_ok=True)

    def select_references(
        self,
        entries: Sequence[DatasetEntry],
        target_formula: str,
        top_k: int = 5,
        prefer_prototype_match: bool = True,
        persist: bool = False,
    ) -> List[DatasetEntry]:
        """Rank and select the top-k reference/prototype templates for a target formula or system."""
        report = self.analyze_references(
            entries=entries,
            target_query=target_formula,
            target_formula=target_formula,
            top_k=top_k,
            prefer_prototype_match=prefer_prototype_match,
            persist=persist,
            strict_chemical_compatibility=False,
        )
        return report["references"]

    def analyze_references(
        self,
        entries: Sequence[DatasetEntry],
        target_query: str = "",
        target_formula: str = "",
        top_k: int = 12,
        prefer_prototype_match: bool = True,
        persist: bool = False,
        strict_chemical_compatibility: bool = True,
    ) -> Dict[str, Any]:
        """Rank reference entries and report match mode, missing elements, and chemical compatibility."""
        if not entries:
            return {
                "references": [],
                "match_mode": "no_compatible_reference",
                "requested_elements": [],
                "missing_elements": [],
                "exact_count": 0,
                "subset_count": 0,
                "notice": "No crystal entries are available in the loaded dataset(s).",
            }

        raw_els, _ = parse_elements_detailed(target_query or target_formula)
        target_elements = set(raw_els)
        target_comp: Optional[Composition] = None
        f_clean = (target_formula or "").strip()
        if f_clean and "-" not in f_clean and "," not in f_clean and " " not in f_clean:
            try:
                target_comp = Composition(f_clean)
            except Exception:
                target_comp = None

        available_elements = {el for entry in entries for el in entry.elements}
        missing_elements = sorted(target_elements - available_elements)

        scored: List[tuple[float, DatasetEntry]] = []
        foreign_templates: List[Dict[str, Any]] = []
        exact_comp_count = 0
        exact_el_count = 0
        subset_count = 0

        for entry in entries:
            entry_elems = set(entry.elements)
            foreign = sorted(entry_elems - target_elements) if target_elements else []
            if target_elements and foreign:
                # An entry with elements absent from the requested composition (e.g. BaTiO3 for SO4Cl2)
                # is NOT a chemically compatible reference crystal.
                if entry_elems & target_elements:
                    foreign_templates.append(
                        {
                            "material_id": entry.material_id,
                            "formula": entry.formula,
                            "dataset_name": entry.dataset_name,
                            "foreign_elements": foreign,
                        }
                    )
                if strict_chemical_compatibility:
                    continue

            if target_comp is not None and entry.structure.composition.reduced_formula == target_comp.reduced_formula:
                exact_comp_count += 1
            if target_elements and entry_elems == target_elements:
                exact_el_count += 1
            elif target_elements and entry_elems.issubset(target_elements):
                subset_count += 1

            score = self._compatibility_score(
                entry=entry,
                target_elements=target_elements,
                target_comp=target_comp,
                prefer_prototype_match=prefer_prototype_match,
            )
            scored.append((score, entry))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        selected = [entry for _, entry in scored[: max(1, top_k)]] if scored else []

        if persist and selected:
            self._persist_references(selected, target_formula or target_query)

        if not target_elements:
            match_mode = "unfiltered"
            notice = "Showing dataset crystal templates across MP-20, Perov-5, Carbon-24 & MatBench MP Gap."
        elif exact_comp_count > 0:
            match_mode = "exact_composition"
            notice = (
                f"Dataset reference found: {exact_comp_count} exact composition match(es) "
                f"({target_comp.reduced_formula})."
            )
        elif exact_el_count > 0:
            match_mode = "exact_elements"
            notice = (
                f"Dataset reference found: {exact_el_count} element-system match(es) for "
                f"{', '.join(sorted(target_elements))}."
            )
        elif subset_count > 0:
            match_mode = "subset_match"
            notice = (
                f"Dataset reference found: {subset_count} element-subset template(s) within "
                f"{{{', '.join(sorted(target_elements))}}}."
            )
        else:
            match_mode = "no_compatible_reference"
            absent_note = (
                f" Element(s) absent from the 4 datasets: {', '.join(missing_elements)}."
                if missing_elements
                else ""
            )
            notice = (
                f"No dataset reference found for {{{', '.join(sorted(target_elements))}}}.{absent_note}"
            )

        return {
            "references": selected,
            "geometric_templates": foreign_templates[:top_k],
            "match_mode": match_mode,
            "requested_elements": sorted(target_elements),
            "missing_elements": missing_elements,
            "exact_count": max(exact_comp_count, exact_el_count),
            "subset_count": subset_count,
            "notice": notice,
        }

    def _compatibility_score(
        self,
        entry: DatasetEntry,
        target_elements: set[str],
        target_comp: Optional[Composition],
        prefer_prototype_match: bool,
    ) -> float:
        entry_comp = entry.structure.composition
        entry_elements = {el.symbol for el in entry_comp.elements}

        exact_comp_bonus = 0.0
        exact_el_bonus = 0.0
        if target_comp is not None and entry_comp.reduced_formula == target_comp.reduced_formula:
            exact_comp_bonus = 3.0
        if target_elements and entry_elements == target_elements:
            exact_el_bonus = 2.0

        # Element overlap (Jaccard)
        union = target_elements | entry_elements
        overlap = len(target_elements & entry_elements) / max(1, len(union))

        # Stoichiometric ratio match (e.g. ABX3 vs ABO3)
        stoich_score = 0.0
        if target_comp is not None:
            target_counts = sorted(target_comp.reduced_composition.values())
            entry_counts = sorted(entry_comp.reduced_composition.values())
            if len(target_counts) == len(entry_counts):
                stoich_score = 1.0 if target_counts == entry_counts else 0.5
        elif len(target_elements) == len(entry_elements):
            stoich_score = 0.65
        elif len(target_elements) >= 3 and len(entry_elements) == 3:
            stoich_score = 0.35

        # Stability preference from reference dataset metadata
        stability_bonus = 0.0
        if entry.e_above_hull is not None:
            stability_bonus = max(0.0, 1.0 - min(entry.e_above_hull, 1.0)) * 0.35
        elif entry.formation_energy_per_atom is not None:
            stability_bonus = max(0.0, min(0.35, -entry.formation_energy_per_atom * 0.08))

        prototype_weight = 0.50 if prefer_prototype_match else 0.25
        return (
            exact_comp_bonus
            + exact_el_bonus
            + overlap * 1.4
            + stoich_score * prototype_weight
            + stability_bonus
        )

    def _persist_references(self, entries: Sequence[DatasetEntry], target_formula: str) -> None:
        prefix = sanitize_filename(target_formula, "target")
        for idx, entry in enumerate(entries):
            out_file = self.reference_dir / f"{prefix}_ref_{idx}_{entry.material_id}.cif"
            try:
                entry.structure.to(filename=str(out_file), fmt="cif")
            except Exception as exc:
                logger.debug("Could not persist reference CIF %s: %s", out_file, exc)
