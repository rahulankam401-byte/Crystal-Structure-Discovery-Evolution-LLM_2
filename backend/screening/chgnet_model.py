"""Pretrained CHGNet model loader, PyTorch/CUDA/CPU compatibility inspector, and singleton cache."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pymatgen.core import Structure

from backend.screening.chgnet_config import CHGNetConfig

logger = logging.getLogger(__name__)


class CHGNetModelManager:
    """Manages loading and compatibility checking for the official pretrained CHGNet model."""

    MAX_ATOMIC_NUMBER = 94
    _shared_model: Any = None
    _shared_info: Optional[Dict[str, Any]] = None

    def __init__(self, config: Optional[CHGNetConfig] = None) -> None:
        self.config = config or CHGNetConfig()

    @staticmethod
    def inspect_runtime() -> Dict[str, Any]:
        """Inspect PyTorch, CUDA, ASE, and CHGNet availability and versions."""
        info: Dict[str, Any] = {
            "torch_installed": False,
            "torch_version": None,
            "cuda_available": False,
            "cuda_device_name": None,
            "ase_installed": False,
            "ase_version": None,
            "chgnet_installed": False,
            "chgnet_version": None,
        }
        try:
            import torch  # type: ignore

            info["torch_installed"] = True
            info["torch_version"] = str(torch.__version__)
            info["cuda_available"] = bool(torch.cuda.is_available())
            if info["cuda_available"]:
                info["cuda_device_name"] = str(torch.cuda.get_device_name(0))
        except Exception:
            pass

        try:
            import ase  # type: ignore

            info["ase_installed"] = True
            info["ase_version"] = str(ase.__version__)
        except Exception:
            pass

        try:
            import chgnet  # type: ignore

            info["chgnet_installed"] = True
            info["chgnet_version"] = str(getattr(chgnet, "__version__", "installed"))
        except Exception:
            pass

        return info

    def resolve_device(self) -> str:
        """Choose cuda or cpu based on config and torch.cuda.is_available()."""
        runtime = self.inspect_runtime()
        req = (self.config.device or "auto").lower()
        if req == "cuda" and runtime["cuda_available"]:
            return "cuda"
        if req == "auto" and runtime["cuda_available"]:
            return "cuda"
        return "cpu"

    def load_pretrained(self, force_reload: bool = False) -> Tuple[Any, Dict[str, Any]]:
        """Load official pretrained CHGNet weights and return (model, metadata)."""
        if CHGNetModelManager._shared_model is not None and not force_reload:
            return CHGNetModelManager._shared_model, dict(CHGNetModelManager._shared_info or {})

        runtime = self.inspect_runtime()
        if not runtime["chgnet_installed"] or not runtime["torch_installed"]:
            raise RuntimeError(
                "Pretrained CHGNet requires torch and chgnet installed."
            )

        from chgnet.model import CHGNet  # type: ignore

        device = self.resolve_device()
        local_weights = sorted(self.config.model_dir.glob("*.pth*"))
        if local_weights:
            model = CHGNet.from_file(str(local_weights[0]), use_device=device)
            checkpoint_source = str(local_weights[0])
        else:
            model = CHGNet.load(model_name=self.config.checkpoint_name, use_device=device)
            checkpoint_source = f"official_pretrained:{self.config.checkpoint_name}"

        metadata = {
            **runtime,
            "device_used": device,
            "checkpoint": checkpoint_source,
            "pretrained_only": self.config.pretrained_only,
            "num_parameters": int(sum(p.numel() for p in model.parameters())),
        }
        CHGNetModelManager._shared_model = model
        CHGNetModelManager._shared_info = metadata
        logger.info(
            "Loaded pretrained CHGNet (%s) on device=%s (%d params)",
            checkpoint_source,
            device,
            metadata["num_parameters"],
        )
        return model, dict(metadata)

    def check_structure_compatibility(self, structure: Structure) -> Tuple[bool, List[str]]:
        """Validate crystal structure compatibility with CHGNet before inference."""
        reasons: List[str] = []
        if len(structure) == 0:
            reasons.append("Structure contains zero atoms.")
            return False, reasons
        if len(structure) > self.config.max_atoms:
            reasons.append(
                f"Atom count {len(structure)} exceeds limit ({self.config.max_atoms})."
            )
        if not np.isfinite(structure.volume) or structure.volume <= 1e-3:
            reasons.append("Invalid or degenerate unit cell volume.")
        for site in structure:
            if not site.is_ordered:
                reasons.append(f"Disordered site '{site.species_string}' not supported.")
                break
            z = int(site.specie.Z)
            if z < 1 or z > self.MAX_ATOMIC_NUMBER:
                reasons.append(
                    f"Element {site.specie.symbol} (Z={z}) outside supported Z=[1, {self.MAX_ATOMIC_NUMBER}]."
                )
        return len(reasons) == 0, reasons
