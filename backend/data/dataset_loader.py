"""Dataset loader for MP-20, Perov-5, Carbon-24, and MatBench MP Gap with automatic column detection and provenance tracking."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from pymatgen.core import Structure

from backend.config import settings
from backend.utils.helpers import safe_json_dump, structure_fingerprint_id

logger = logging.getLogger(__name__)


@dataclass
class DatasetEntry:
    """Normalized crystal dataset record with strict property provenance."""

    material_id: str
    formula: str
    structure: Structure
    dataset_name: str
    split: str = "train"
    formation_energy_per_atom: Optional[float] = None
    e_above_hull: Optional[float] = None
    band_gap: Optional[float] = None
    energy_per_atom: Optional[float] = None
    total_energy: Optional[float] = None
    spacegroup_number: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def elements(self) -> List[str]:
        return [el.symbol for el in self.structure.composition.elements]

    @property
    def atom_count(self) -> int:
        return len(self.structure)

    def to_summary_dict(self) -> Dict[str, Any]:
        """Return lightweight JSON-serializable summary without fabricating missing properties."""
        lat = self.structure.lattice
        return {
            "material_id": self.material_id,
            "formula": self.formula,
            "full_formula": self.structure.composition.formula,
            "elements": self.elements,
            "dataset_name": self.dataset_name,
            "split": self.split,
            "atom_count": len(self.structure),
            "num_sites": len(self.structure),
            "lattice_parameters": {
                "a": round(float(lat.a), 4),
                "b": round(float(lat.b), 4),
                "c": round(float(lat.c), 4),
                "alpha": round(float(lat.alpha), 2),
                "beta": round(float(lat.beta), 2),
                "gamma": round(float(lat.gamma), 2),
            },
            "volume": round(float(self.structure.volume), 4),
            "density": round(float(self.structure.density), 4),
            "spacegroup_number": self.spacegroup_number,
            "formation_energy_per_atom": self.formation_energy_per_atom,
            "e_above_hull": self.e_above_hull,
            "band_gap": self.band_gap,
            "energy_per_atom": self.energy_per_atom,
            "total_energy": self.total_energy,
        }


class DatasetLoader:
    """Loads crystal datasets from CSV and JSON formats with schema auto-detection and reporting."""

    SUPPORTED_DATASETS = ("mp20", "perov_5", "carbon_24", "matbench_mp_gap")
    _RAW_CACHE: Dict[Tuple[str, str, str], Tuple[List[DatasetEntry], Dict[str, Any]]] = {}

    STRUCTURE_KEYS = ("cif", "cif_str", "structure", "structure_dict", "poscar")
    ID_KEYS = ("material_id", "id", "task_id", "mp_id", "uid")
    FORMULA_KEYS = ("pretty_formula", "formula", "reduced_formula", "composition", "formula_pretty")
    FORMATION_ENERGY_KEYS = ("formation_energy_per_atom", "e_form", "formation_energy")
    E_HULL_KEYS = ("e_above_hull", "energy_above_hull", "e_hull")
    BAND_GAP_KEYS = ("band_gap", "gap_pbe", "gap", "e_gap")
    ENERGY_PER_ATOM_KEYS = ("energy_per_atom", "final_energy_per_atom")
    TOTAL_ENERGY_KEYS = ("total_energy", "energy", "final_energy")
    SPACEGROUP_KEYS = ("spacegroup_number", "spacegroup", "sg_number")

    def __init__(
        self,
        datasets_dir: Optional[Path] = None,
        processed_dir: Optional[Path] = None,
    ) -> None:
        self.datasets_dir = Path(datasets_dir or settings.datasets_dir)
        self.processed_dir = Path(processed_dir or settings.processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def list_available_datasets(self) -> List[Dict[str, Any]]:
        """Discover available datasets and splits on disk."""
        inventory: List[Dict[str, Any]] = []
        for name in self.SUPPORTED_DATASETS:
            ds_dir = self.datasets_dir / name
            if not ds_dir.exists():
                continue
            if name == "matbench_mp_gap":
                json_file = ds_dir / "mp_gap.json"
                if json_file.exists():
                    inventory.append(
                        {"name": name, "splits": ["all"], "path": str(json_file), "format": "json"}
                    )
            else:
                splits = [
                    split
                    for split in ("train", "val", "test")
                    if (ds_dir / f"{split}.csv").exists()
                ]
                inventory.append(
                    {"name": name, "splits": splits, "path": str(ds_dir), "format": "csv"}
                )
        return inventory

    @classmethod
    def detect_columns(cls, columns: List[str]) -> Dict[str, Optional[str]]:
        """Automatically map dataset columns/keys to canonical roles without conflating properties."""
        lower_map = {col.lower(): col for col in columns}

        def _pick(candidates: Tuple[str, ...]) -> Optional[str]:
            for cand in candidates:
                if cand in lower_map:
                    return lower_map[cand]
            return None

        return {
            "structure": _pick(cls.STRUCTURE_KEYS),
            "material_id": _pick(cls.ID_KEYS),
            "formula": _pick(cls.FORMULA_KEYS),
            "formation_energy_per_atom": _pick(cls.FORMATION_ENERGY_KEYS),
            "e_above_hull": _pick(cls.E_HULL_KEYS),
            "band_gap": _pick(cls.BAND_GAP_KEYS),
            "energy_per_atom": _pick(cls.ENERGY_PER_ATOM_KEYS),
            "total_energy": _pick(cls.TOTAL_ENERGY_KEYS),
            "spacegroup_number": _pick(cls.SPACEGROUP_KEYS),
        }

    def load_dataset(
        self,
        dataset_name: str,
        split: str = "train",
        limit: Optional[int] = None,
    ) -> List[DatasetEntry]:
        """Load structures from the requested dataset and split."""
        entries, _ = self.load_dataset_with_stats(dataset_name, split=split, limit=limit)
        return entries

    def load_dataset_with_stats(
        self,
        dataset_name: str,
        split: str = "train",
        limit: Optional[int] = None,
    ) -> Tuple[List[DatasetEntry], Dict[str, Any]]:
        """Load structures and return detailed parsing, missing-value, and duplicate statistics."""
        if dataset_name not in self.SUPPORTED_DATASETS:
            raise ValueError(
                f"Unsupported dataset '{dataset_name}'. Supported: {self.SUPPORTED_DATASETS}"
            )

        cache_key = (str(self.datasets_dir.resolve()), dataset_name, split)
        if limit is None and cache_key in DatasetLoader._RAW_CACHE:
            cached_entries, cached_stats = DatasetLoader._RAW_CACHE[cache_key]
            cloned = [
                DatasetEntry(
                    material_id=e.material_id,
                    formula=e.formula,
                    structure=e.structure.copy(),
                    dataset_name=e.dataset_name,
                    split=e.split,
                    formation_energy_per_atom=e.formation_energy_per_atom,
                    e_above_hull=e.e_above_hull,
                    band_gap=e.band_gap,
                    energy_per_atom=e.energy_per_atom,
                    total_energy=e.total_energy,
                    spacegroup_number=e.spacegroup_number,
                    metadata=dict(e.metadata),
                )
                for e in cached_entries
            ]
            return cloned, dict(cached_stats)

        if dataset_name == "matbench_mp_gap":
            entries, stats = self._load_matbench_mp_gap(limit=limit)
        else:
            entries, stats = self._load_csv_dataset(dataset_name, split=split, limit=limit)

        if limit is None:
            DatasetLoader._RAW_CACHE[cache_key] = (entries, dict(stats))

        logger.info(
            "Loaded %d/%d structures from dataset=%s split=%s (success=%.1f%%)",
            stats["parsed_count"],
            stats["total_rows"],
            dataset_name,
            split,
            stats["parse_success_rate"] * 100.0,
        )
        return entries, stats

    def _load_csv_dataset(
        self, dataset_name: str, split: str = "train", limit: Optional[int] = None
    ) -> Tuple[List[DatasetEntry], Dict[str, Any]]:
        csv_path = self.datasets_dir / dataset_name / f"{split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset split file not found: {csv_path}")

        df = pd.read_csv(csv_path)
        if limit is not None and limit > 0:
            df = df.head(limit)

        col_map = self.detect_columns(list(df.columns))
        struct_col = col_map["structure"]
        missing_values = {str(col): int(df[col].isna().sum()) for col in df.columns}

        entries: List[DatasetEntry] = []
        failed_count = 0
        seen_struct_fps: set[str] = set()
        seen_formulas: set[str] = set()
        duplicate_structures = 0
        duplicate_compositions = 0

        for idx, row in df.iterrows():
            raw_struct = row.get(struct_col) if struct_col else None
            structure = self._parse_structure_field(raw_struct, col_hint=struct_col)
            if structure is None:
                failed_count += 1
                continue

            fp = structure_fingerprint_id(structure)
            if fp in seen_struct_fps:
                duplicate_structures += 1
            seen_struct_fps.add(fp)

            formula = (
                str(row.get(col_map["formula"]))
                if col_map["formula"] and pd.notna(row.get(col_map["formula"]))
                else structure.composition.reduced_formula
            )
            if formula in seen_formulas:
                duplicate_compositions += 1
            seen_formulas.add(formula)

            mat_id = (
                str(row.get(col_map["material_id"]))
                if col_map["material_id"] and pd.notna(row.get(col_map["material_id"]))
                else f"{dataset_name}_{split}_{idx}"
            )

            sg_num = (
                self._safe_int(row.get(col_map["spacegroup_number"]))
                if col_map["spacegroup_number"]
                else None
            )
            if sg_num is None:
                try:
                    sg_num = int(structure.get_space_group_info(symprec=0.1)[1])
                except Exception:
                    sg_num = None

            entries.append(
                DatasetEntry(
                    material_id=mat_id,
                    formula=formula,
                    structure=structure,
                    dataset_name=dataset_name,
                    split=split,
                    formation_energy_per_atom=self._get_row_float(
                        row, col_map["formation_energy_per_atom"]
                    ),
                    e_above_hull=self._get_row_float(row, col_map["e_above_hull"]),
                    band_gap=self._get_row_float(row, col_map["band_gap"]),
                    energy_per_atom=self._get_row_float(row, col_map["energy_per_atom"]),
                    total_energy=self._get_row_float(row, col_map["total_energy"]),
                    spacegroup_number=sg_num,
                    metadata={
                        "source_file": str(csv_path),
                        "structure_fingerprint": fp,
                        "row_index": int(idx) if isinstance(idx, (int,)) else str(idx),
                    },
                )
            )

        total_rows = len(df)
        stats = {
            "dataset_name": dataset_name,
            "split": split,
            "source_file": str(csv_path),
            "total_rows": total_rows,
            "parsed_count": len(entries),
            "failed_count": failed_count,
            "parse_success_rate": round(len(entries) / max(1, total_rows), 4),
            "duplicate_structures": duplicate_structures,
            "duplicate_compositions": duplicate_compositions,
            "unique_formulas": len(seen_formulas),
            "detected_columns": col_map,
            "raw_columns": list(df.columns),
            "missing_values": missing_values,
        }
        return entries, stats

    def _load_matbench_mp_gap(
        self, limit: Optional[int] = None
    ) -> Tuple[List[DatasetEntry], Dict[str, Any]]:
        json_path = self.datasets_dir / "matbench_mp_gap" / "mp_gap.json"
        if not json_path.exists():
            raise FileNotFoundError(f"Matbench JSON file not found: {json_path}")

        with json_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)

        records = payload.get("data", payload) if isinstance(payload, dict) else payload
        if not isinstance(records, list):
            raise ValueError(f"Expected list of records in {json_path}")
        if limit is not None and limit > 0:
            records = records[:limit]

        all_keys: List[str] = sorted({str(k) for rec in records if isinstance(rec, dict) for k in rec.keys()})
        col_map = self.detect_columns(all_keys)
        struct_key = col_map["structure"] or "structure"
        missing_values = {
            k: sum(1 for rec in records if not isinstance(rec, dict) or rec.get(k) is None)
            for k in all_keys
        }

        entries: List[DatasetEntry] = []
        failed_count = 0
        seen_struct_fps: set[str] = set()
        seen_formulas: set[str] = set()
        duplicate_structures = 0
        duplicate_compositions = 0

        for idx, rec in enumerate(records):
            if not isinstance(rec, dict):
                failed_count += 1
                continue
            structure = self._parse_structure_field(rec.get(struct_key), col_hint=struct_key)
            if structure is None:
                failed_count += 1
                continue

            fp = structure_fingerprint_id(structure)
            if fp in seen_struct_fps:
                duplicate_structures += 1
            seen_struct_fps.add(fp)

            formula_key = col_map["formula"]
            formula = (
                str(rec.get(formula_key))
                if formula_key and rec.get(formula_key) is not None
                else structure.composition.reduced_formula
            )
            if formula in seen_formulas:
                duplicate_compositions += 1
            seen_formulas.add(formula)

            id_key = col_map["material_id"]
            mat_id = (
                str(rec.get(id_key))
                if id_key and rec.get(id_key) is not None
                else f"mp_gap_{idx}"
            )

            sg_num = self._safe_int(rec.get(col_map["spacegroup_number"])) if col_map["spacegroup_number"] else None
            if sg_num is None:
                try:
                    sg_num = int(structure.get_space_group_info(symprec=0.1)[1])
                except Exception:
                    sg_num = None

            entries.append(
                DatasetEntry(
                    material_id=mat_id,
                    formula=formula,
                    structure=structure,
                    dataset_name="matbench_mp_gap",
                    split="all",
                    formation_energy_per_atom=self._safe_float(
                        rec.get(col_map["formation_energy_per_atom"])
                        if col_map["formation_energy_per_atom"]
                        else None
                    ),
                    e_above_hull=self._safe_float(
                        rec.get(col_map["e_above_hull"]) if col_map["e_above_hull"] else None
                    ),
                    band_gap=self._safe_float(
                        rec.get(col_map["band_gap"]) if col_map["band_gap"] else None
                    ),
                    energy_per_atom=self._get_dict_float(rec, col_map["energy_per_atom"]),
                    total_energy=self._get_dict_float(rec, col_map["total_energy"]),
                    spacegroup_number=sg_num,
                    metadata={"source_file": str(json_path), "structure_fingerprint": fp, "row_index": idx},
                )
            )

        total_rows = len(records)
        stats = {
            "dataset_name": "matbench_mp_gap",
            "split": "all",
            "source_file": str(json_path),
            "total_rows": total_rows,
            "parsed_count": len(entries),
            "failed_count": failed_count,
            "parse_success_rate": round(len(entries) / max(1, total_rows), 4),
            "duplicate_structures": duplicate_structures,
            "duplicate_compositions": duplicate_compositions,
            "unique_formulas": len(seen_formulas),
            "detected_columns": col_map,
            "raw_columns": all_keys,
            "missing_values": missing_values,
        }
        return entries, stats

    def generate_summary_report(self, save: bool = True) -> Dict[str, Any]:
        """Inspect every available dataset split and save a factual summary report."""
        inventory = self.list_available_datasets()
        splits_report: List[Dict[str, Any]] = []
        total_records = 0
        total_parsed = 0

        for item in inventory:
            ds_name = item["name"]
            for split in item["splits"]:
                entries, stats = self.load_dataset_with_stats(ds_name, split=split)
                total_records += stats["total_rows"]
                total_parsed += stats["parsed_count"]
                if entries:
                    atom_counts = [len(e.structure) for e in entries]
                    stats["atom_count_range"] = [min(atom_counts), max(atom_counts)]
                    stats["elements_covered"] = sorted(
                        {el for e in entries for el in e.elements}
                    )
                    stats["available_properties"] = [
                        prop
                        for prop in (
                            "formation_energy_per_atom",
                            "e_above_hull",
                            "band_gap",
                            "energy_per_atom",
                            "total_energy",
                            "spacegroup_number",
                        )
                        if any(getattr(e, prop) is not None for e in entries)
                    ]
                else:
                    stats["atom_count_range"] = None
                    stats["elements_covered"] = []
                    stats["available_properties"] = []
                stats["structure_format"] = (
                    "Pymatgen JSON" if ds_name == "matbench_mp_gap" else "CIF (CSV)"
                )
                splits_report.append(stats)

        report = {
            "datasets_dir": str(self.datasets_dir),
            "total_datasets": len(inventory),
            "total_records": total_records,
            "total_parsed": total_parsed,
            "overall_parse_success_rate": round(total_parsed / max(1, total_records), 4),
            "splits": splits_report,
        }
        if save:
            out_path = self.processed_dir / "dataset_summary_report.json"
            safe_json_dump(report, out_path)
            report["report_path"] = str(out_path)
        return report

    @staticmethod
    def _parse_structure_field(raw: Any, col_hint: Optional[str] = None) -> Optional[Structure]:
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            return None
        try:
            if isinstance(raw, dict):
                return Structure.from_dict(raw)
            if isinstance(raw, str):
                text = raw.strip()
                if not text:
                    return None
                if text.startswith("{"):
                    return Structure.from_dict(json.loads(text))
                fmt = "poscar" if col_hint and "poscar" in col_hint.lower() else "cif"
                return Structure.from_str(text, fmt=fmt)
        except Exception as exc:
            logger.debug("Structure parse failed: %s", exc)
        return None

    @classmethod
    def _get_row_float(cls, row: Any, col: Optional[str]) -> Optional[float]:
        if not col:
            return None
        return cls._safe_float(row.get(col))

    @classmethod
    def _get_dict_float(cls, rec: Dict[str, Any], key: Optional[str]) -> Optional[float]:
        if not key:
            return None
        return cls._safe_float(rec.get(key))

    @staticmethod
    def _safe_float(value: Any) -> Optional[float]:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _safe_int(value: Any) -> Optional[int]:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
