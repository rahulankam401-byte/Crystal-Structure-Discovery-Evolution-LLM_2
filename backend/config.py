"""Centralized configuration for Crystal Structure Discovery."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass
class Settings:
    """Application settings loaded from environment variables and defaults."""

    app_name: str = os.getenv("APP_NAME", "CrystalEvolution AI")
    app_env: str = os.getenv("APP_ENV", "development")
    host: str = os.getenv("HOST", "127.0.0.1")
    port: int = int(os.getenv("PORT", "8000"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    # Directories
    base_dir: Path = BASE_DIR
    datasets_dir: Path = BASE_DIR / "datasets"
    data_dir: Path = BASE_DIR / "data"
    processed_dir: Path = BASE_DIR / "data" / "processed"
    reference_dir: Path = BASE_DIR / "data" / "reference_structures"
    generated_dir: Path = BASE_DIR / "data" / "generated_structures"
    models_dir: Path = BASE_DIR / "models"
    chgnet_dir: Path = BASE_DIR / "models" / "chgnet"
    auxiliary_models_dir: Path = BASE_DIR / "models" / "auxiliary_models"
    results_dir: Path = BASE_DIR / "results"
    candidates_dir: Path = BASE_DIR / "results" / "candidates"
    cif_dir: Path = BASE_DIR / "results" / "cif_files"
    poscar_dir: Path = BASE_DIR / "results" / "poscar_files"
    metrics_dir: Path = BASE_DIR / "results" / "metrics"
    graphs_dir: Path = BASE_DIR / "results" / "graphs"
    benchmark_dir: Path = BASE_DIR / "results" / "benchmark"
    experiments_dir: Path = BASE_DIR / "experiments"

    # Screening & relaxation (CHGNet pretrained potential, zero external LLM APIs)
    screening_backend: str = os.getenv("SCREENING_BACKEND", "auto")
    max_relaxation_steps: int = int(os.getenv("MAX_RELAXATION_STEPS", "25"))
    relaxation_fmax: float = float(os.getenv("RELAXATION_FMAX", "0.05"))

    # Evolution defaults
    default_population_size: int = int(os.getenv("DEFAULT_POPULATION_SIZE", "12"))
    default_generations: int = int(os.getenv("DEFAULT_GENERATIONS", "5"))
    default_mutation_rate: float = float(os.getenv("DEFAULT_MUTATION_RATE", "0.35"))
    default_crossover_rate: float = float(os.getenv("DEFAULT_CROSSOVER_RATE", "0.40"))
    random_seed: int = int(os.getenv("RANDOM_SEED", "42"))

    # CORS
    cors_origins: List[str] = field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.getenv(
                "CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
            ).split(",")
            if origin.strip()
        ]
    )

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        dirs = [
            self.datasets_dir,
            self.processed_dir,
            self.reference_dir,
            self.generated_dir,
            self.chgnet_dir,
            self.auxiliary_models_dir,
            self.candidates_dir,
            self.cif_dir,
            self.poscar_dir,
            self.metrics_dir,
            self.graphs_dir,
            self.benchmark_dir,
            self.experiments_dir / "fixed_mutation",
            self.experiments_dir / "adaptive_mutation",
        ]
        for directory in dirs:
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
