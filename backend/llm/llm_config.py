"""Offline configuration descriptor for evolutionary crystallographic operators (Gemini removed)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from backend.config import settings


@dataclass
class LLMConfig:
    """Configuration for offline crystallographic mutation/crossover operators."""

    provider: str = "crystallographic_operators"
    model_name: str = "crystallographic_operators_v1"
    temperature: float = 0.0
    pretrained_only: bool = False

    def describe_hardware_and_model(self) -> Dict[str, Any]:
        return {
            "active_provider": self.provider,
            "active_model": self.model_name,
            "mode": "offline_crystallographic_operators",
            "gemini_removed": True,
        }
