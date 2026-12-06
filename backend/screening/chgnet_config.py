"""Configuration for pretrained CHGNet evaluation and structure relaxation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from backend.config import settings


@dataclass
class CHGNetConfig:
    """Settings for official pretrained CHGNet inference and relaxation."""

    backend: str = os.getenv("SCREENING_BACKEND", settings.screening_backend or "auto")
    checkpoint_name: str = os.getenv("CHGNET_CHECKPOINT", "0.3.0")
    model_dir: Path = settings.chgnet_dir
    device: str = os.getenv("CHGNET_DEVICE", "auto")  # auto | cpu | cuda
    max_atoms: int = int(os.getenv("CHGNET_MAX_ATOMS", "128"))
    max_relaxation_steps: int = int(os.getenv("MAX_RELAXATION_STEPS", str(settings.max_relaxation_steps)))
    relaxation_fmax: float = float(os.getenv("RELAXATION_FMAX", str(settings.relaxation_fmax)))
    pretrained_only: bool = True
    use_cache: bool = True
