"""Offline crystallographic proposal client (external Gemini/paid LLM APIs removed)."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from backend.llm.llm_config import LLMConfig


class LLMClient:
    """Offline operator stub preserving structural validation compatibility without external APIs."""

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> None:
        self.config = config or LLMConfig()
        self.calls_total: int = 0
        self.json_parse_success: int = 0
        self.json_parse_failed: int = 0
        self.last_error: Optional[str] = None

    @property
    def active_provider(self) -> str:
        return "crystallographic_operators"

    @property
    def active_model_name(self) -> str:
        return "crystallographic_operators_v1"

    def model_metadata(self) -> Dict[str, Any]:
        return {
            **self.config.describe_hardware_and_model(),
            "active_provider": self.active_provider,
            "active_model": self.active_model_name,
            "calls_total": self.calls_total,
        }

    def generate_json(self, prompt: str, system_instruction: str = "") -> Dict[str, Any]:
        return {"_fallback": True, "provider": self.active_provider}

    @staticmethod
    def _parse_json_response(text: str) -> Dict[str, Any]:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("Expected top-level JSON object.")
        return parsed
