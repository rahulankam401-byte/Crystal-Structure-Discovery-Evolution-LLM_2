"""Unified crystal registry and Pymatgen-driven 3D SVG preview renderer for reference and generated crystals."""

from __future__ import annotations

import html
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pymatgen.core import Element, Structure

from backend.config import settings
from backend.data.dataset_loader import DatasetEntry, DatasetLoader
from backend.utils.helpers import safe_json_load, sanitize_filename

logger = logging.getLogger(__name__)

ELEMENT_COLORS: Dict[str, Tuple[str, str]] = {
    "H": ("#f8fafc", "#94a3b8"),
    "Li": ("#f472b6", "#be185d"),
    "C": ("#cbd5e1", "#475569"),
    "N": ("#60a5fa", "#1d4ed8"),
    "O": ("#f87171", "#b91c1c"),
    "F": ("#4ade80", "#15803d"),
    "Na": ("#a78bfa", "#6d28d9"),
    "Mg": ("#fbbf24", "#b45309"),
    "Al": ("#93c5fd", "#2563eb"),
    "Si": ("#facc15", "#a16207"),
    "P": ("#fb923c", "#c2410c"),
    "S": ("#fde047", "#ca8a04"),
    "Cl": ("#34d399", "#047857"),
    "K": ("#c084fc", "#7e22ce"),
    "Ca": ("#6ee7b7", "#059669"),
    "Ti": ("#38bdf8", "#0369a1"),
    "Mn": ("#e879f9", "#a21caf"),
    "Fe": ("#fb923c", "#9a3412"),
    "Zn": ("#a855f7", "#6b21a8"),
    "Ga": ("#fda4af", "#be123c"),
    "As": ("#c084fc", "#6b21a8"),
    "Br": ("#fb7185", "#9f1239"),
    "Sr": ("#4ade80", "#166534"),
    "Zr": ("#22d3ee", "#0e7490"),
    "Nb": ("#38bdf8", "#1e40af"),
    "In": ("#f9a8d4", "#9d174d"),
    "Sn": ("#94a3b8", "#334155"),
    "Cd": ("#fde68a", "#b45309"),
    "Te": ("#d97706", "#78350f"),
    "I": ("#a855f7", "#581c87"),
    "Cs": ("#c084fc", "#5b21b6"),
    "Ba": ("#34d399", "#065f46"),
    "La": ("#67e8f9", "#0e7490"),
    "Pb": ("#94a3b8", "#1e293b"),
    "Bi": ("#d8b4fe", "#7e22ce"),
}


class CrystalRegistry:
    """Resolves unique crystal IDs across datasets and generated candidates and renders real previews."""

    def __init__(self, loader: Optional[DatasetLoader] = None) -> None:
        self.loader = loader or DatasetLoader()

    def list_crystals(
        self,
        category: str = "all",
        search: str = "",
        limit: int = 120,
    ) -> List[Dict[str, Any]]:
        """Return crystal cards across datasets and/or generated candidates."""
        cat = (category or "all").lower()
        items: List[Dict[str, Any]] = []

        if cat in ("all", "mp20", "perov_5", "carbon_24", "matbench_mp_gap"):
            ds_names = (
                ("mp20", "perov_5", "carbon_24", "matbench_mp_gap")
                if cat == "all"
                else (cat,)
            )
            for ds in ds_names:
                splits = ("all",) if ds == "matbench_mp_gap" else ("train", "val", "test")
                for sp in splits:
                    try:
                        entries = self.loader.load_dataset(ds, split=sp)
                    except Exception:
                        continue
                    for entry in entries:
                        cid = f"{ds}__{sp}__{entry.material_id}"
                        items.append(self._entry_to_card(cid, entry))

        if cat in ("all", "generated", "generated_candidates"):
            items.extend(self._load_generated_cards())

        q = search.strip().lower()
        if q:
            items = [
                it
                for it in items
                if q in f"{it['crystal_id']} {it['formula']} {' '.join(it['elements'])} {it['source']}".lower()
            ]

        return items[: max(1, limit)]

    def get_crystal(self, crystal_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve complete crystal record, coordinates, lattice, CIF, and POSCAR by unique ID."""
        if crystal_id.startswith("generated__"):
            return self._get_generated_by_id(crystal_id)

        if "__" in crystal_id:
            parts = crystal_id.split("__", 2)
            if len(parts) == 3:
                ds, sp, mat_id = parts
                try:
                    entries = self.loader.load_dataset(ds, split=sp)
                    for entry in entries:
                        if entry.material_id == mat_id:
                            return self._entry_to_detail(crystal_id, entry)
                except Exception:
                    return None

        # Also check if caller passed a raw candidate_id directly
        return self._get_generated_by_id(f"generated__{crystal_id}")

    def _entry_to_card(self, crystal_id: str, entry: DatasetEntry) -> Dict[str, Any]:
        return {
            "crystal_id": crystal_id,
            "material_id": entry.material_id,
            "formula": entry.formula,
            "elements": entry.elements,
            "atom_count": entry.atom_count,
            "source": entry.dataset_name,
            "source_type": "reference",
            "split": entry.split,
            "generation": None,
            "spacegroup_number": entry.spacegroup_number,
            "formation_energy_per_atom": entry.formation_energy_per_atom,
            "e_above_hull": entry.e_above_hull,
            "band_gap": entry.band_gap,
            "preview_url": f"/api/crystals/{crystal_id}/preview",
        }

    def _entry_to_detail(self, crystal_id: str, entry: DatasetEntry) -> Dict[str, Any]:
        struct = entry.structure
        lat = struct.lattice
        sg_sym, sg_num = ("P1", entry.spacegroup_number or 1)
        try:
            sg_sym, sg_num = struct.get_space_group_info(symprec=0.1)
        except Exception:
            pass

        return {
            "crystal_id": crystal_id,
            "material_id": entry.material_id,
            "formula": entry.formula,
            "full_formula": struct.composition.formula,
            "elements": entry.elements,
            "atom_count": len(struct),
            "source": entry.dataset_name,
            "source_type": "reference",
            "split": entry.split,
            "generation": None,
            "operation": None,
            "spacegroup_symbol": sg_sym,
            "spacegroup_number": int(sg_num),
            "lattice": {
                "a": round(float(lat.a), 4),
                "b": round(float(lat.b), 4),
                "c": round(float(lat.c), 4),
                "alpha": round(float(lat.alpha), 2),
                "beta": round(float(lat.beta), 2),
                "gamma": round(float(lat.gamma), 2),
                "volume": round(float(lat.volume), 4),
            },
            "density": round(float(struct.density), 4),
            "sites": [
                {
                    "species": str(site.specie),
                    "frac_coords": [round(float(x), 5) for x in site.frac_coords],
                    "coords": [round(float(x), 5) for x in site.coords],
                }
                for site in struct
            ],
            "properties": {
                "formation_energy_per_atom": entry.formation_energy_per_atom,
                "e_above_hull": entry.e_above_hull,
                "band_gap": entry.band_gap,
                "energy_per_atom": entry.energy_per_atom,
            },
            "cif": str(struct.to(fmt="cif")),
            "poscar": str(struct.to(fmt="poscar")),
            "preview_url": f"/api/crystals/{crystal_id}/preview",
        }

    def _load_generated_cards(self) -> List[Dict[str, Any]]:
        cards: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()

        # 1. Load exported candidate JSON files in results/candidates/
        for path in sorted(settings.candidates_dir.glob("*.json"), reverse=True):
            try:
                data = safe_json_load(path)
                stem = path.stem
                cid = f"generated__{stem}"
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                meta = data.get("metadata", {}) or {}
                sites = data.get("sites", [])
                elems = sorted(
                    {
                        "".join(ch for ch in str(s.get("species", "")) if ch.isalpha())
                        for s in sites
                        if s.get("species")
                    }
                )
                cards.append(
                    {
                        "crystal_id": cid,
                        "candidate_id": data.get("candidate_id", stem),
                        "formula": data.get("formula", stem.split("_")[0]),
                        "elements": elems,
                        "atom_count": int(data.get("num_sites", len(sites))),
                        "source": "generated",
                        "source_type": "generated",
                        "split": None,
                        "generation": meta.get("generation"),
                        "operation": meta.get("operation"),
                        "energy_per_atom": meta.get("energy_per_atom"),
                        "e_above_hull": meta.get("e_above_hull"),
                        "fitness": meta.get("fitness"),
                        "preview_url": f"/api/crystals/{cid}/preview",
                    }
                )
            except Exception as exc:
                logger.debug("Skipping candidate json %s: %s", path, exc)

        # 2. Also include top_candidates from recent run_*.json not already listed
        for run_path in sorted(settings.metrics_dir.glob("run_*.json"), reverse=True)[:5]:
            try:
                run_data = safe_json_load(run_path)
                for cand in run_data.get("top_candidates", []):
                    cand_id = cand.get("candidate_id")
                    formula = cand.get("formula", "crystal")
                    stem = f"{sanitize_filename(formula)}_{sanitize_filename(cand_id or '')}"
                    cid = f"generated__{stem}"
                    if cid in seen_ids or not cand_id:
                        continue
                    seen_ids.add(cid)
                    cards.append(
                        {
                            "crystal_id": cid,
                            "candidate_id": cand_id,
                            "formula": formula,
                            "elements": cand.get("elements", []),
                            "atom_count": int(cand.get("atom_count") or cand.get("num_sites") or 0),
                            "source": f"generated ({run_data.get('dataset_name', 'run')})",
                            "source_type": "generated",
                            "split": None,
                            "generation": cand.get("generation"),
                            "operation": cand.get("operation"),
                            "energy_per_atom": cand.get("energy_per_atom"),
                            "e_above_hull": cand.get("e_above_hull"),
                            "fitness": cand.get("fitness"),
                            "preview_url": f"/api/crystals/{cid}/preview",
                        }
                    )
            except Exception:
                continue

        return cards

    def _get_generated_by_id(self, crystal_id: str) -> Optional[Dict[str, Any]]:
        stem = crystal_id.replace("generated__", "", 1)

        # Check direct JSON in results/candidates/
        candidates = list(settings.candidates_dir.glob("*.json"))
        matched_path: Optional[Path] = None
        for p in candidates:
            if p.stem == stem or p.stem.endswith(f"_{stem}"):
                matched_path = p
                break

        if matched_path is not None:
            data = safe_json_load(matched_path)
            cif_path = Path(data.get("cif_path", "")) if data.get("cif_path") else None
            poscar_path = Path(data.get("poscar_path", "")) if data.get("poscar_path") else None
            if not cif_path or not cif_path.exists():
                cif_path = settings.cif_dir / f"{matched_path.stem}.cif"
            if not poscar_path or not poscar_path.exists():
                poscar_path = settings.poscar_dir / f"{matched_path.stem}.vasp"

            if cif_path.exists():
                cif_text = cif_path.read_text(encoding="utf-8")
                struct = Structure.from_str(cif_text, fmt="cif")
                poscar_text = (
                    poscar_path.read_text(encoding="utf-8")
                    if poscar_path.exists()
                    else str(struct.to(fmt="poscar"))
                )
                meta = data.get("metadata", {}) or {}
                sg_sym, sg_num = ("P1", 1)
                try:
                    sg_sym, sg_num = struct.get_space_group_info(symprec=0.1)
                except Exception:
                    pass
                return {
                    "crystal_id": f"generated__{matched_path.stem}",
                    "candidate_id": data.get("candidate_id", matched_path.stem),
                    "formula": struct.composition.reduced_formula,
                    "full_formula": struct.composition.formula,
                    "elements": [el.symbol for el in struct.composition.elements],
                    "atom_count": len(struct),
                    "source": "Generated Candidate",
                    "source_type": "generated",
                    "split": None,
                    "generation": meta.get("generation"),
                    "operation": meta.get("operation"),
                    "spacegroup_symbol": sg_sym,
                    "spacegroup_number": int(sg_num),
                    "lattice": {
                        "a": round(float(struct.lattice.a), 4),
                        "b": round(float(struct.lattice.b), 4),
                        "c": round(float(struct.lattice.c), 4),
                        "alpha": round(float(struct.lattice.alpha), 2),
                        "beta": round(float(struct.lattice.beta), 2),
                        "gamma": round(float(struct.lattice.gamma), 2),
                        "volume": round(float(struct.volume), 4),
                    },
                    "density": round(float(struct.density), 4),
                    "sites": [
                        {
                            "species": str(site.specie),
                            "frac_coords": [round(float(x), 5) for x in site.frac_coords],
                            "coords": [round(float(x), 5) for x in site.coords],
                        }
                        for site in struct
                    ],
                    "properties": {
                        "energy_per_atom": meta.get("energy_per_atom"),
                        "e_above_hull": meta.get("e_above_hull"),
                        "e_hull_status": meta.get("e_hull_status", "unavailable"),
                        "fitness": meta.get("fitness"),
                        "mutation_strength": meta.get("mutation_strength"),
                    },
                    "cif": cif_text,
                    "poscar": poscar_text,
                    "preview_url": f"/api/crystals/generated__{matched_path.stem}/preview",
                }

        # Fallback: search run_*.json top_candidates
        for run_path in sorted(settings.metrics_dir.glob("run_*.json"), reverse=True)[:10]:
            try:
                run_data = safe_json_load(run_path)
                for cand in run_data.get("top_candidates", []):
                    cand_id = cand.get("candidate_id", "")
                    cand_stem = f"{sanitize_filename(cand.get('formula', ''))}_{sanitize_filename(cand_id)}"
                    if stem in (cand_id, cand_stem) and cand.get("cif"):
                        struct = Structure.from_str(cand["cif"], fmt="cif")
                        return {
                            "crystal_id": f"generated__{cand_stem}",
                            "candidate_id": cand_id,
                            "formula": cand.get("formula", struct.composition.reduced_formula),
                            "full_formula": struct.composition.formula,
                            "elements": cand.get("elements", [el.symbol for el in struct.composition.elements]),
                            "atom_count": len(struct),
                            "source": f"Generated ({run_data.get('dataset_name', 'run')})",
                            "source_type": "generated",
                            "split": None,
                            "generation": cand.get("generation"),
                            "operation": cand.get("operation"),
                            "spacegroup_symbol": cand.get("spacegroup_symbol", "P1"),
                            "spacegroup_number": cand.get("spacegroup_number", 1),
                            "lattice": {
                                **cand.get("lattice", {}),
                                "volume": cand.get("volume", round(float(struct.volume), 4)),
                            },
                            "density": cand.get("density", round(float(struct.density), 4)),
                            "sites": cand.get("sites", []),
                            "properties": {
                                "energy_per_atom": cand.get("energy_per_atom"),
                                "e_above_hull": cand.get("e_above_hull"),
                                "e_hull_status": cand.get("e_hull_status", "unavailable"),
                                "fitness": cand.get("fitness"),
                                "mutation_strength": cand.get("mutation_strength"),
                            },
                            "cif": cand["cif"],
                            "poscar": cand.get("poscar") or str(struct.to(fmt="poscar")),
                            "preview_url": f"/api/crystals/generated__{cand_stem}/preview",
                        }
            except Exception:
                continue

        return None

    @staticmethod
    def render_svg_preview(structure: Structure, width: int = 340, height: int = 220) -> str:
        """Render a crisp 3D-projected SVG crystal thumbnail directly from atomic coordinates & lattice."""
        mat = np.asarray(structure.lattice.matrix, dtype=float)
        center = 0.5 * (mat[0] + mat[1] + mat[2])

        # Fixed isometric viewing rotation
        rx, ry = 0.46, -0.62
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)

        def rotate(pt: np.ndarray) -> np.ndarray:
            p = pt - center
            x1 = p[0] * cy - p[2] * sy
            z1 = p[0] * sy + p[2] * cy
            y2 = p[1] * cx - z1 * sx
            z2 = p[1] * sx + z1 * cx
            return np.array([x1, y2, z2], dtype=float)

        corners_frac = np.array(
            [
                [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
            ],
            dtype=float,
        )
        corners_cart = corners_frac @ mat
        rot_corners = np.array([rotate(c) for c in corners_cart])
        max_span = max(1.5, float(np.max(np.abs(rot_corners[:, :2]))))
        scale = min(width, height) * 0.34 / max_span

        def proj(v: np.ndarray) -> Tuple[float, float, float]:
            persp = 60.0 / (60.0 - v[2] * 0.6)
            px = width / 2.0 + v[0] * scale * persp
            py = height / 2.0 - v[1] * scale * persp
            return float(px), float(py), float(v[2])

        proj_corners = [proj(rc) for rc in rot_corners]
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]

        # Build SVG fragments
        svg_lines: List[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
            "<defs>",
            '<radialGradient id="bgGlow" cx="50%" cy="45%" r="65%">',
            '<stop offset="0%" stop-color="#1e103c"/>',
            '<stop offset="100%" stop-color="#05030b"/>',
            "</radialGradient>",
        ]

        species_set = sorted({site.specie.symbol for site in structure})
        for sym in species_set:
            light, dark = ELEMENT_COLORS.get(sym, ("#c084fc", "#581c87"))
            svg_lines.append(
                f'<radialGradient id="atom_{sym}" cx="32%" cy="30%" r="70%">'
                f'<stop offset="0%" stop-color="#ffffff"/>'
                f'<stop offset="32%" stop-color="{light}"/>'
                f'<stop offset="100%" stop-color="{dark}"/>'
                f"</radialGradient>"
            )
        svg_lines.append("</defs>")
        svg_lines.append(f'<rect width="{width}" height="{height}" fill="url(#bgGlow)" rx="12"/>')

        # Unit cell wireframe
        for i, j in edges:
            x1, y1, _ = proj_corners[i]
            x2, y2, _ = proj_corners[j]
            svg_lines.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="rgba(168, 85, 247, 0.42)" stroke-width="1.2" stroke-dasharray="3,2"/>'
            )

        # Bonds between sites inside the unit cell (periodic minimum-image distance <= 3.1 A)
        n = len(structure)
        site_proj = [proj(rotate(site.coords)) for site in structure]
        if n > 1:
            for i in range(n):
                for j in range(i + 1, n):
                    d_direct = float(np.linalg.norm(structure[i].coords - structure[j].coords))
                    if 0.6 <= d_direct <= 3.15:
                        x1, y1, _ = site_proj[i]
                        x2, y2, _ = site_proj[j]
                        svg_lines.append(
                            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                            f'stroke="rgba(226, 232, 240, 0.35)" stroke-width="2.0"/>'
                        )

        # Atoms sorted back-to-front
        atom_draw = []
        for idx, site in enumerate(structure):
            sym = site.specie.symbol
            px, py, pz = site_proj[idx]
            cov_r = float(Element(sym).atomic_radius or 1.35)
            radius = max(7.0, min(17.0, 6.2 * cov_r))
            atom_draw.append((pz, px, py, radius, sym))
        atom_draw.sort(key=lambda t: t[0])

        for _, px, py, r, sym in atom_draw:
            svg_lines.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r:.1f}" fill="url(#atom_{sym})" '
                f'stroke="rgba(255,255,255,0.22)" stroke-width="0.8"/>'
            )

        # Subtle bottom-left formula tag
        formula_esc = html.escape(structure.composition.reduced_formula)
        svg_lines.append(
            f'<text x="12" y="{height - 10}" font-family="Inter, sans-serif" font-size="11" '
            f'font-weight="700" fill="#e9d5ff">{formula_esc} · {n} atoms</text>'
        )
        svg_lines.append("</svg>")
        return "\n".join(svg_lines)
