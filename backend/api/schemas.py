"""Pydantic request and response schemas for the CrystalForge AI FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


class DiscoveryRequest(BaseModel):
    elements_query: str = Field(default="", description="Chemical elements, e.g. 'Li Fe O'")
    target_formula: str = Field(default="", description="Optional target formula, e.g. 'SrTiO3'")
    dataset_name: str = Field(
        default="auto",
        examples=["auto", "perov_5", "mp20", "carbon_24", "matbench_mp_gap"],
    )
    population_size: int = Field(default=8, ge=3, le=60)
    generations: int = Field(default=4, ge=1, le=40)
    initial_mutation_strength: float = Field(default=1.0, ge=0.1, le=3.0)
    mutation_rate: float = Field(default=0.45, ge=0.05, le=1.0)
    crossover_rate: float = Field(default=0.40, ge=0.0, le=1.0)
    adaptive_mutation: bool = Field(default=True)
    relax_candidates: bool = Field(default=True)
    max_candidates: int = Field(default=80, ge=3, le=500)
    seed: int = Field(default=42)
    export_top_k: int = Field(default=15, ge=1, le=50)
    uploaded_cif: Optional[str] = Field(default=None)
    reference_material_id: Optional[str] = Field(default=None)
    reference_crystal_id: Optional[str] = Field(default=None)
    preserve_composition: bool = Field(default=True)

    @model_validator(mode="after")
    def validate_query_present(self) -> "DiscoveryRequest":
        if not self.elements_query.strip() and not self.target_formula.strip():
            raise ValueError("Provide at least one of 'elements_query' or 'target_formula'.")
        return self


class ValidateStructureRequest(BaseModel):
    cif: str = Field(..., min_length=10)
    allowed_elements: Optional[List[str]] = None
    expected_formula: Optional[str] = None
    preserve_stoichiometry: bool = True


class ScreenStructureRequest(BaseModel):
    cif: str = Field(..., min_length=10)
    relax: bool = Field(default=False)


class BenchmarkTargetItem(BaseModel):
    target_formula: str = Field(..., min_length=1)
    dataset_name: str = Field(default="perov_5")


class BenchmarkRequest(BaseModel):
    targets: Optional[List[BenchmarkTargetItem]] = None
    population_size: int = Field(default=6, ge=3, le=30)
    generations: int = Field(default=4, ge=1, le=20)
    initial_mutation_strength: float = Field(default=1.0, ge=0.1, le=3.0)
    max_candidates: int = Field(default=80, ge=5, le=500)
    seed: int = Field(default=42)


class HealthResponse(BaseModel):
    status: str
    app_name: str
    screening_backend: str
    evolution_strategy: str
    datasets_available: List[str]
