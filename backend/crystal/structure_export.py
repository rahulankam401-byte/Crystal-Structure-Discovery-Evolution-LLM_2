"""Export crystal structures to CIF, POSCAR, and JSON metadata files."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from pymatgen.core import Structure

from backend.config import settings
from backend.utils.helpers import safe_json_dump, sanitize_filename, structure_fingerprint_id

logger = logging.getLogger(__name__)


class StructureExporter:
    """Writes crystal structures in CIF, VASP POSCAR, and JSON formats."""

    def __init__(
        self,
        cif_dir: Optional[Path] = None,
        poscar_dir: Optional[Path] = None,
        candidates_dir: Optional[Path] = None,
    ) -> None:
        self.cif_dir = Path(cif_dir or settings.cif_dir)
        self.poscar_dir = Path(poscar_dir or settings.poscar_dir)
        self.candidates_dir = Path(candidates_dir or settings.candidates_dir)
        for directory in (self.cif_dir, self.poscar_dir, self.candidates_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def to_cif_string(self, structure: Structure) -> str:
        """Serialize structure as CIF text."""
        return str(structure.to(fmt="cif"))

    def to_poscar_string(self, structure: Structure) -> str:
        """Serialize structure as VASP POSCAR text."""
        return str(structure.to(fmt="poscar"))

    def export_structure(
        self,
        structure: Structure,
        candidate_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """Save CIF, POSCAR, and JSON candidate record to results directories."""
        formula = sanitize_filename(structure.composition.reduced_formula, "crystal")
        uid = sanitize_filename(candidate_id or structure_fingerprint_id(structure))
        stem = f"{formula}_{uid}"

        cif_path = self.cif_dir / f"{stem}.cif"
        poscar_path = self.poscar_dir / f"{stem}.vasp"
        json_path = self.candidates_dir / f"{stem}.json"

        cif_text = self.to_cif_string(structure)
        poscar_text = self.to_poscar_string(structure)

        cif_path.write_text(cif_text, encoding="utf-8")
        poscar_path.write_text(poscar_text, encoding="utf-8")

        payload = {
            "candidate_id": uid,
            "formula": structure.composition.reduced_formula,
            "num_sites": len(structure),
            "lattice": {
                "a": float(structure.lattice.a),
                "b": float(structure.lattice.b),
                "c": float(structure.lattice.c),
                "alpha": float(structure.lattice.alpha),
                "beta": float(structure.lattice.beta),
                "gamma": float(structure.lattice.gamma),
                "volume": float(structure.volume),
            },
            "sites": [
                {
                    "species": str(site.specie),
                    "frac_coords": [float(x) for x in site.frac_coords],
                    "coords": [float(x) for x in site.coords],
                }
                for site in structure
            ],
            "cif_path": str(cif_path),
            "poscar_path": str(poscar_path),
            "metadata": metadata or {},
        }
        safe_json_dump(payload, json_path)

        return {
            "cif_path": str(cif_path),
            "poscar_path": str(poscar_path),
            "json_path": str(json_path),
        }
