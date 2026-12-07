"""Crystal structure relaxation with compatibility checks, caching, and before/after telemetry."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from pymatgen.core import Lattice, Structure

from backend.config import settings
from backend.screening.chgnet_screening import CHGNetScreener, ScreeningResult
from backend.utils.helpers import sanitize_filename, structure_fingerprint_id

logger = logging.getLogger(__name__)


@dataclass
class RelaxationResult:
    """Output of crystal geometry optimization with before/after comparison."""

    relaxed_structure: Structure
    initial_energy_per_atom: float
    final_energy_per_atom: float
    initial_max_force: float
    final_max_force: float
    steps: int
    converged: bool
    status: str  # converged | max_steps_reached | failed | incompatible
    backend_used: str
    cached: bool = False
    error_message: Optional[str] = None
    saved_cif_path: Optional[str] = None
    energy_trajectory: List[float] = field(default_factory=list)
    comparison: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "initial_energy_per_atom": round(self.initial_energy_per_atom, 5),
            "final_energy_per_atom": round(self.final_energy_per_atom, 5),
            "initial_max_force": round(self.initial_max_force, 5),
            "final_max_force": round(self.final_max_force, 5),
            "steps": self.steps,
            "converged": self.converged,
            "status": self.status,
            "backend_used": self.backend_used,
            "cached": self.cached,
            "error_message": self.error_message,
            "saved_cif_path": self.saved_cif_path,
            "energy_trajectory": [round(x, 5) for x in self.energy_trajectory],
            "comparison": self.comparison,
        }


class StructureRelaxer:
    """Relaxes atomic coordinates and lattice volume, logging before/after deltas."""

    def __init__(
        self,
        screener: Optional[CHGNetScreener] = None,
        max_steps: Optional[int] = None,
        fmax: Optional[float] = None,
        use_cache: bool = True,
    ) -> None:
        self.screener = screener or CHGNetScreener()
        self.max_steps = max_steps if max_steps is not None else settings.max_relaxation_steps
        self.fmax = fmax if fmax is not None else settings.relaxation_fmax
        self.use_cache = use_cache
        self._cache: Dict[str, RelaxationResult] = {}
        self._chgnet_optimizer: Any = None

    def relax(
        self,
        structure: Structure,
        relax_cell: bool = True,
        save_dir: Optional[Path] = None,
    ) -> RelaxationResult:
        """Relax the structure and optionally save the relaxed CIF."""
        ok, reasons = self.screener.check_compatibility(structure)
        if not ok:
            return RelaxationResult(
                relaxed_structure=structure.copy(),
                initial_energy_per_atom=0.0,
                final_energy_per_atom=0.0,
                initial_max_force=0.0,
                final_max_force=0.0,
                steps=0,
                converged=False,
                status="incompatible",
                backend_used=self.screener.active_backend,
                error_message="; ".join(reasons),
                comparison={"termination_reason": f"incompatible: {'; '.join(reasons)}"},
            )

        cache_key = f"{self.screener.active_backend}:{int(relax_cell)}:{structure_fingerprint_id(structure)}"
        if self.use_cache and cache_key in self._cache:
            cached = self._cache[cache_key]
            return RelaxationResult(
                relaxed_structure=cached.relaxed_structure.copy(),
                initial_energy_per_atom=cached.initial_energy_per_atom,
                final_energy_per_atom=cached.final_energy_per_atom,
                initial_max_force=cached.initial_max_force,
                final_max_force=cached.final_max_force,
                steps=cached.steps,
                converged=cached.converged,
                status=cached.status,
                backend_used=cached.backend_used,
                cached=True,
                error_message=cached.error_message,
                energy_trajectory=list(cached.energy_trajectory),
                comparison=dict(cached.comparison),
            )

        try:
            if self.screener.active_backend == "chgnet":
                res = self._relax_chgnet(structure, relax_cell=relax_cell)
            else:
                res = self._relax_surrogate(structure, relax_cell=relax_cell)
        except Exception as exc:
            logger.warning("Relaxation failed (%s); returning unrelaxed structure.", exc)
            initial = self.screener.predict(structure)
            comp = self._build_comparison(structure, structure, initial, initial)
            comp["termination_reason"] = f"failed: {str(exc)[:140]}"
            comp["steps_run"] = 0
            comp["max_steps_limit"] = self.max_steps
            comp["fmax_threshold"] = self.fmax
            comp["initial_max_force"] = round(float(initial.max_force), 5)
            comp["final_max_force"] = round(float(initial.max_force), 5)
            res = RelaxationResult(
                relaxed_structure=structure.copy(),
                initial_energy_per_atom=initial.energy_per_atom,
                final_energy_per_atom=initial.energy_per_atom,
                initial_max_force=initial.max_force,
                final_max_force=initial.max_force,
                steps=0,
                converged=False,
                status="failed",
                backend_used=self.screener.active_backend,
                error_message=str(exc),
                energy_trajectory=[initial.energy_per_atom],
                comparison=comp,
            )

        if self.use_cache:
            self._cache[cache_key] = res
        if save_dir is not None and res.status in ("converged", "max_steps_reached"):
            out_dir = Path(save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            stem = sanitize_filename(
                f"{res.relaxed_structure.composition.reduced_formula}_{structure_fingerprint_id(res.relaxed_structure)}"
            )
            cif_path = out_dir / f"{stem}_relaxed.cif"
            res.relaxed_structure.to(filename=str(cif_path), fmt="cif")
            res.saved_cif_path = str(cif_path)
        return res

    def _relax_chgnet(self, structure: Structure, relax_cell: bool = True) -> RelaxationResult:
        from chgnet.model import StructOptimizer  # type: ignore

        initial = self.screener.predict(structure)
        if self._chgnet_optimizer is None:
            self._chgnet_optimizer = StructOptimizer(
                model=self.screener._chgnet_model,
                use_device=self.screener.device_used,
            )
        result = self._chgnet_optimizer.relax(
            structure,
            fmax=self.fmax,
            steps=self.max_steps,
            relax_cell=relax_cell,
            verbose=False,
        )
        final_struct = result["final_structure"]
        traj = result.get("trajectory")
        energies = [float(e) / len(final_struct) for e in getattr(traj, "energies", [])] if traj else []
        final = self.screener.predict(final_struct)
        converged = final.max_force <= self.fmax
        steps_used = len(energies) or self.max_steps
        comp = self._build_comparison(structure, final_struct, initial, final)
        comp["steps_run"] = steps_used
        comp["max_steps_limit"] = self.max_steps
        comp["fmax_threshold"] = self.fmax
        comp["initial_max_force"] = round(float(initial.max_force), 5)
        comp["final_max_force"] = round(float(final.max_force), 5)
        comp["termination_reason"] = (
            f"converged (fmax={final.max_force:.4f} <= {self.fmax} eV/A in {steps_used} steps)"
            if converged
            else f"max_steps_reached (fmax={final.max_force:.4f} > {self.fmax} eV/A after {steps_used} steps)"
        )
        return RelaxationResult(
            relaxed_structure=final_struct,
            initial_energy_per_atom=initial.energy_per_atom,
            final_energy_per_atom=final.energy_per_atom,
            initial_max_force=initial.max_force,
            final_max_force=final.max_force,
            steps=steps_used,
            converged=converged,
            status="converged" if converged else "max_steps_reached",
            backend_used="chgnet",
            energy_trajectory=energies or [initial.energy_per_atom, final.energy_per_atom],
            comparison=comp,
        )

    def _relax_surrogate(self, structure: Structure, relax_cell: bool = True) -> RelaxationResult:
        current = structure.copy()
        initial_eval: ScreeningResult = self.screener.predict(current)
        trajectory: List[float] = [initial_eval.energy_per_atom]
        best_struct = current.copy()
        best_eval = initial_eval

        step_size = 0.04
        steps_run = 0

        for step in range(1, self.max_steps + 1):
            steps_run = step
            eval_res = self.screener.predict(current)
            if eval_res.max_force <= self.fmax:
                best_struct = current.copy()
                best_eval = eval_res
                break

            forces = np.asarray(eval_res.forces, dtype=float)
            max_f = max(eval_res.max_force, 1e-8)
            disp = forces * min(step_size, 0.08 / max_f)
            candidate = Structure(
                current.lattice,
                current.species,
                current.cart_coords + disp,
                coords_are_cartesian=True,
            )

            if relax_cell and step % 3 == 0:
                candidate = self._line_search_cell_scale(candidate)

            cand_eval = self.screener.predict(candidate)
            if cand_eval.energy_per_atom <= eval_res.energy_per_atom:
                current = candidate
                step_size = min(0.08, step_size * 1.1)
                trajectory.append(cand_eval.energy_per_atom)
                if cand_eval.energy_per_atom <= best_eval.energy_per_atom:
                    best_struct = current.copy()
                    best_eval = cand_eval
            else:
                step_size *= 0.5
                trajectory.append(eval_res.energy_per_atom)
                if step_size < 1e-4:
                    break

        converged = best_eval.max_force <= self.fmax
        return RelaxationResult(
            relaxed_structure=best_struct,
            initial_energy_per_atom=initial_eval.energy_per_atom,
            final_energy_per_atom=best_eval.energy_per_atom,
            initial_max_force=initial_eval.max_force,
            final_max_force=best_eval.max_force,
            steps=steps_run,
            converged=converged,
            status="converged" if converged else "max_steps_reached",
            backend_used="surrogate",
            energy_trajectory=trajectory,
            comparison=self._build_comparison(structure, best_struct, initial_eval, best_eval),
        )

    def _line_search_cell_scale(self, structure: Structure) -> Structure:
        best_struct = structure
        best_e = self.screener.predict(structure).energy_per_atom
        for scale in (0.985, 0.995, 1.005, 1.015):
            trial = Structure(
                Lattice(structure.lattice.matrix * scale),
                structure.species,
                structure.frac_coords,
                coords_are_cartesian=False,
            )
            e = self.screener.predict(trial).energy_per_atom
            if e < best_e:
                best_e = e
                best_struct = trial
        return best_struct

    @staticmethod
    def _build_comparison(
        initial_struct: Structure,
        final_struct: Structure,
        initial_eval: ScreeningResult,
        final_eval: ScreeningResult,
    ) -> Dict[str, Any]:
        init_vol = float(initial_struct.volume)
        final_vol = float(final_struct.volume)
        vol_pct = ((final_vol - init_vol) / max(1e-6, init_vol)) * 100.0
        force_red = (
            ((initial_eval.max_force - final_eval.max_force) / initial_eval.max_force) * 100.0
            if initial_eval.max_force > 1e-8
            else 0.0
        )

        # Compute max fractional-wrapped atomic shift in Cartesian A
        frac_diff = np.mod(final_struct.frac_coords - initial_struct.frac_coords + 0.5, 1.0) - 0.5
        cart_shifts = np.linalg.norm(final_struct.lattice.get_cartesian_coords(frac_diff), axis=1)
        max_disp = float(np.max(cart_shifts)) if len(cart_shifts) else 0.0

        return {
            "initial_volume": round(init_vol, 4),
            "final_volume": round(final_vol, 4),
            "volume_change_pct": round(float(vol_pct), 3),
            "energy_delta_per_atom": round(
                float(final_eval.energy_per_atom - initial_eval.energy_per_atom), 5
            ),
            "force_reduction_pct": round(float(force_red), 2),
            "max_atomic_displacement_angstrom": round(max_disp, 4),
        }
