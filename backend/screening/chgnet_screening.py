"""CHGNet potential energy and force screening with pretrained model loading, caching, and surrogate fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pymatgen.core import Element, Structure

from backend.screening.chgnet_config import CHGNetConfig
from backend.screening.chgnet_model import CHGNetModelManager
from backend.utils.helpers import structure_fingerprint_id

logger = logging.getLogger(__name__)


@dataclass
class ScreeningResult:
    """Energy, forces, and provenance metrics predicted for a crystal structure."""

    total_energy: float
    energy_per_atom: float
    forces: List[List[float]]
    max_force: float
    rms_force: float
    backend_used: str
    is_compatible: bool = True
    compatibility_reasons: List[str] = field(default_factory=list)
    evaluation_failed: bool = False
    cached: bool = False
    is_dft: bool = False
    magmoms: List[float] = field(default_factory=list)
    stress: Optional[List[List[float]]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_energy": round(self.total_energy, 5),
            "energy_per_atom": round(self.energy_per_atom, 5),
            "max_force": round(self.max_force, 5),
            "rms_force": round(self.rms_force, 5),
            "backend_used": self.backend_used,
            "is_compatible": self.is_compatible,
            "compatibility_reasons": self.compatibility_reasons,
            "cached": self.cached,
            "is_dft": self.is_dft,
            "energy_note": "Pretrained ML potential / surrogate potential energy (not DFT total energy or E_hull).",
        }


class CHGNetScreener:
    """Evaluates crystal energies and forces using pretrained CHGNet (or surrogate fallback) with caching."""

    def __init__(
        self,
        backend: Optional[str] = None,
        model_path: Optional[Path] = None,
        max_atoms: int = 128,
        use_cache: bool = True,
        config: Optional[CHGNetConfig] = None,
    ) -> None:
        self.config = config or CHGNetConfig()
        if backend is not None:
            self.config.backend = backend
        if model_path is not None:
            self.config.model_dir = Path(model_path)
        self.config.max_atoms = max_atoms
        self.config.use_cache = use_cache

        self.requested_backend = (self.config.backend or "auto").lower()
        self.use_cache = self.config.use_cache
        self.model_manager = CHGNetModelManager(self.config)
        self._chgnet_model: Any = None
        self._model_metadata: Dict[str, Any] = {}
        self._active_backend: str = "surrogate"
        self._cache: Dict[str, ScreeningResult] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self._init_backend()

    def _init_backend(self) -> None:
        if self.requested_backend == "surrogate":
            self._active_backend = "surrogate"
            self._model_metadata = {
                **self.model_manager.inspect_runtime(),
                "device_used": "cpu",
                "checkpoint": "surrogate_morse_potential",
                "pretrained_only": True,
            }
            return

        try:
            model, meta = self.model_manager.load_pretrained()
            self._chgnet_model = model
            self._model_metadata = meta
            self._active_backend = "chgnet"
        except Exception as exc:
            if self.requested_backend == "chgnet":
                logger.warning("CHGNet explicitly requested but unavailable (%s); using surrogate.", exc)
            else:
                logger.info("CHGNet unavailable (%s); using physics surrogate screener.", exc)
            self._chgnet_model = None
            self._model_metadata = {
                **self.model_manager.inspect_runtime(),
                "device_used": "cpu",
                "checkpoint": "surrogate_fallback",
                "fallback_reason": str(exc),
            }
            self._active_backend = "surrogate"

    @property
    def active_backend(self) -> str:
        return self._active_backend

    @property
    def device_used(self) -> str:
        return str(self._model_metadata.get("device_used", "cpu"))

    @property
    def model_metadata(self) -> Dict[str, Any]:
        return dict(self._model_metadata)

    def check_compatibility(self, structure: Structure) -> Tuple[bool, List[str]]:
        """Check if a structure is compatible with CHGNet / atomistic screening."""
        return self.model_manager.check_structure_compatibility(structure)

    def predict(self, structure: Structure) -> ScreeningResult:
        """Check compatibility, consult cache, and predict energy & forces."""
        ok, reasons = self.check_compatibility(structure)
        if not ok:
            return ScreeningResult(
                total_energy=0.0,
                energy_per_atom=0.0,
                forces=[[0.0, 0.0, 0.0] for _ in range(len(structure))],
                max_force=0.0,
                rms_force=0.0,
                backend_used=self._active_backend,
                is_compatible=False,
                compatibility_reasons=reasons,
            )

        fp = f"{self._active_backend}:{structure_fingerprint_id(structure)}"
        if self.use_cache and fp in self._cache:
            self.cache_hits += 1
            cached = self._cache[fp]
            return ScreeningResult(
                total_energy=cached.total_energy,
                energy_per_atom=cached.energy_per_atom,
                forces=cached.forces,
                max_force=cached.max_force,
                rms_force=cached.rms_force,
                backend_used=cached.backend_used,
                is_compatible=True,
                compatibility_reasons=[],
                cached=True,
                is_dft=False,
                magmoms=cached.magmoms,
                stress=cached.stress,
            )

        self.cache_misses += 1
        if self._active_backend == "chgnet" and self._chgnet_model is not None:
            try:
                res = self._predict_chgnet(structure)
                if not np.isfinite(res.energy_per_atom) or not np.isfinite(res.max_force):
                    raise ValueError("CHGNet produced non-finite energy or forces.")
            except Exception as exc:
                logger.warning("CHGNet prediction failed on structure (%s); reporting failure honestly.", exc)
                res = ScreeningResult(
                    total_energy=0.0,
                    energy_per_atom=0.0,
                    forces=[[0.0, 0.0, 0.0] for _ in range(len(structure))],
                    max_force=0.0,
                    rms_force=0.0,
                    backend_used="chgnet",
                    is_compatible=False,
                    compatibility_reasons=[f"CHGNet evaluation failed: {exc}"],
                    evaluation_failed=True,
                )
        else:
            res = self._predict_surrogate(structure)

        if self.use_cache:
            self._cache[fp] = res
        return res

    def _predict_chgnet(self, structure: Structure) -> ScreeningResult:
        pred = self._chgnet_model.predict_structure(structure)
        e_per_atom = float(pred["e"])
        total_energy = e_per_atom * len(structure)
        forces_arr = np.asarray(pred["f"], dtype=float)
        norms = np.linalg.norm(forces_arr, axis=1)
        magmoms = [float(m) for m in pred.get("m", [0.0] * len(structure))]
        stress = pred.get("s")
        return ScreeningResult(
            total_energy=total_energy,
            energy_per_atom=e_per_atom,
            forces=forces_arr.tolist(),
            max_force=float(np.max(norms)) if len(norms) else 0.0,
            rms_force=float(np.sqrt(np.mean(norms**2))) if len(norms) else 0.0,
            backend_used="chgnet",
            magmoms=magmoms,
            stress=np.asarray(stress, dtype=float).tolist() if stress is not None else None,
        )

    def _predict_surrogate(self, structure: Structure) -> ScreeningResult:
        """Morse pair potential + electronegativity contrast surrogate for offline screening."""
        n = len(structure)
        radii = np.array(
            [float(Element(site.specie.symbol).atomic_radius or 1.35) for site in structure],
            dtype=float,
        )
        electronegs = np.array(
            [
                float(Element(site.specie.symbol).X)
                if Element(site.specie.symbol).X is not None
                and not np.isnan(Element(site.specie.symbol).X)
                else 1.8
                for site in structure
            ],
            dtype=float,
        )

        total_pair_energy = 0.0
        forces = np.zeros((n, 3), dtype=float)
        cutoff = 6.0
        all_neighbors = structure.get_all_neighbors(r=cutoff)

        for i, nbrs in enumerate(all_neighbors):
            r_i = radii[i]
            x_i = electronegs[i]
            cart_i = structure[i].coords
            for nbr in nbrs:
                j = nbr.index
                dist = float(nbr.nn_distance)
                if dist < 1e-4:
                    continue
                r_j = radii[j]
                x_j = electronegs[j]

                r_eq = 0.92 * (r_i + r_j)
                dx = abs(x_i - x_j)
                d_e = 0.45 + 0.35 * dx
                alpha = 1.45

                exp_term = np.exp(-alpha * (dist - r_eq))
                pair_e = 0.5 * d_e * ((1.0 - exp_term) ** 2 - 1.0)
                taper = max(0.0, 1.0 - (dist / cutoff) ** 4)
                total_pair_energy += pair_e * taper

                d_pair_dr = 2.0 * d_e * alpha * (1.0 - exp_term) * exp_term * taper
                vec = cart_i - nbr.coords
                forces[i] += -d_pair_dr * (vec / dist)

        vol_per_atom = structure.volume / max(1, n)
        ideal_vol = float(np.mean((2.0 * radii) ** 3)) * 0.62
        vol_penalty = 0.04 * ((vol_per_atom - ideal_vol) / max(1.0, ideal_vol)) ** 2 * n

        cohesive_offset = -1.6 * n
        total_energy = float(total_pair_energy + vol_penalty + cohesive_offset)
        energy_per_atom = total_energy / n

        norms = np.linalg.norm(forces, axis=1)
        return ScreeningResult(
            total_energy=total_energy,
            energy_per_atom=energy_per_atom,
            forces=forces.tolist(),
            max_force=float(np.max(norms)) if len(norms) else 0.0,
            rms_force=float(np.sqrt(np.mean(norms**2))) if len(norms) else 0.0,
            backend_used="surrogate",
        )
