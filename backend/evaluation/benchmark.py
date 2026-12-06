"""Fair fixed vs. adaptive diversity-aware mutation benchmark runner and chart generator."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.config import settings
from backend.crystal.structure_generator import CrystalStructureGenerator
from backend.data.dataset_loader import DatasetEntry, DatasetLoader
from backend.data.reference_selector import ReferenceSelector
from backend.evaluation.comparison import StrategyComparator
from backend.evaluation.metrics import DiscoveryMetrics
from backend.evolution.evolution_engine import EvolutionConfig, EvolutionEngine
from backend.utils.helpers import safe_json_dump, set_global_seed

logger = logging.getLogger(__name__)


class BenchmarkRunner:
    """Runs controlled, paired A/B benchmarks (Fixed vs. Adaptive Diversity-Aware Mutation)."""

    DEFAULT_BENCHMARK_TARGETS = [
        {"target_formula": "SrTiO3", "dataset_name": "perov_5"},
        {"target_formula": "BaZrO3", "dataset_name": "perov_5"},
        {"target_formula": "MgO", "dataset_name": "mp20"},
    ]

    def __init__(
        self,
        engine: Optional[EvolutionEngine] = None,
        benchmark_dir: Optional[Path] = None,
        graphs_dir: Optional[Path] = None,
    ) -> None:
        self.engine = engine or EvolutionEngine()
        self.benchmark_dir = Path(benchmark_dir or settings.benchmark_dir)
        self.graphs_dir = Path(graphs_dir or settings.graphs_dir)
        self.benchmark_dir.mkdir(parents=True, exist_ok=True)
        self.graphs_dir.mkdir(parents=True, exist_ok=True)

    def run_benchmark(
        self,
        targets: Optional[List[Dict[str, str]]] = None,
        population_size: int = 8,
        generations: int = 5,
        initial_mutation_strength: float = 1.0,
        max_candidates: int = 80,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Run paired Fixed vs. Adaptive experiments using identical initial populations & references."""
        selected_targets = targets or self.DEFAULT_BENCHMARK_TARGETS
        loader = DatasetLoader()
        selector = ReferenceSelector()
        records: List[Dict[str, Any]] = []
        summary_rows: List[Dict[str, Any]] = []

        for item in selected_targets:
            formula = item["target_formula"]
            dataset = item.get("dataset_name", "perov_5")

            # Build identical references & initial population ONCE for both A and B
            set_global_seed(seed)
            entries: List[DatasetEntry] = []
            try:
                entries = loader.load_dataset(dataset, split="train")
            except Exception as exc:
                logger.warning("Dataset load fallback in benchmark for %s: %s", dataset, exc)

            references = selector.select_references(
                entries,
                target_formula=formula,
                top_k=min(6, max(2, population_size // 2)),
            )
            generator = CrystalStructureGenerator(seed=seed)
            shared_init_structures = generator.generate_candidates(
                target_formula=formula,
                references=references,
                num_candidates=population_size,
            )

            fixed_cfg = EvolutionConfig(
                elements_query=formula,
                target_formula=formula,
                dataset_name=dataset,
                population_size=population_size,
                generations=generations,
                initial_mutation_strength=initial_mutation_strength,
                adaptive_mutation=False,
                max_candidates=max_candidates,
                seed=seed,
                export_top_k=3,
            )
            adaptive_cfg = EvolutionConfig(
                elements_query=formula,
                target_formula=formula,
                dataset_name=dataset,
                population_size=population_size,
                generations=generations,
                initial_mutation_strength=initial_mutation_strength,
                adaptive_mutation=True,
                max_candidates=max_candidates,
                seed=seed,
                export_top_k=3,
            )

            fixed_res = self.engine.run(
                fixed_cfg,
                initial_structures=[s.copy() for s in shared_init_structures],
                references_override=references,
            )
            adaptive_res = self.engine.run(
                adaptive_cfg,
                initial_structures=[s.copy() for s in shared_init_structures],
                references_override=references,
            )

            fixed_metrics = DiscoveryMetrics.compute(fixed_res.all_unique_candidates)
            adaptive_metrics = DiscoveryMetrics.compute(adaptive_res.all_unique_candidates)
            comparison = StrategyComparator.compare_runs(fixed_res, adaptive_res)

            records.append(
                {
                    "target_formula": formula,
                    "dataset_name": dataset,
                    "shared_initial_count": len(shared_init_structures),
                    "fixed_mutation": {
                        "metrics": fixed_metrics,
                        "runtime_seconds": round(fixed_res.runtime_seconds, 3),
                        "total_evaluated": fixed_res.total_candidates_evaluated,
                        "history": fixed_res.history,
                    },
                    "adaptive_mutation": {
                        "metrics": adaptive_metrics,
                        "runtime_seconds": round(adaptive_res.runtime_seconds, 3),
                        "total_evaluated": adaptive_res.total_candidates_evaluated,
                        "history": adaptive_res.history,
                    },
                    "comparison": comparison,
                }
            )

            summary_rows.append(
                {
                    "target_formula": formula,
                    "dataset_name": dataset,
                    "fixed_best_fitness": fixed_metrics["best_fitness"],
                    "adaptive_best_fitness": adaptive_metrics["best_fitness"],
                    "fixed_valid_rate": fixed_metrics["valid_rate"],
                    "adaptive_valid_rate": adaptive_metrics["valid_rate"],
                    "fixed_diversity": fixed_metrics["diversity"],
                    "adaptive_diversity": adaptive_metrics["diversity"],
                    "fixed_unique_count": fixed_metrics["unique_structure_count"],
                    "adaptive_unique_count": adaptive_metrics["unique_structure_count"],
                    "fixed_min_energy_per_atom": fixed_metrics["min_energy_per_atom"],
                    "adaptive_min_energy_per_atom": adaptive_metrics["min_energy_per_atom"],
                    "winner": comparison["winner"],
                }
            )

            safe_json_dump(
                fixed_res.to_dict(),
                settings.experiments_dir / "fixed_mutation" / f"{formula}_{dataset}.json",
            )
            safe_json_dump(
                adaptive_res.to_dict(),
                settings.experiments_dir / "adaptive_mutation" / f"{formula}_{dataset}.json",
            )

        aggregate = StrategyComparator.aggregate(records)
        charts = self._generate_all_charts(records)

        report = {
            "fair_protocol": {
                "shared_initial_population": True,
                "shared_references": True,
                "population_size": population_size,
                "generations": generations,
                "initial_mutation_strength": initial_mutation_strength,
                "max_candidates": max_candidates,
                "seed": seed,
            },
            "targets": records,
            "aggregate": aggregate,
            "charts": charts,
        }

        report_json = self.benchmark_dir / "benchmark_report.json"
        summary_csv = self.benchmark_dir / "benchmark_summary.csv"
        safe_json_dump(report, report_json)
        pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)

        return report

    def _generate_all_charts(self, records: List[Dict[str, Any]]) -> List[str]:
        """Generate all 6 required Fixed vs. Adaptive comparison charts from actual histories."""
        if not records:
            return []

        generated_files: List[str] = []
        # Aggregate generation curves across targets
        max_gens = max(
            max(len(r["fixed_mutation"]["history"]), len(r["adaptive_mutation"]["history"]))
            for r in records
        )
        gens = list(range(max_gens))

        def _mean_curve(mode_key: str, metric_key: str) -> List[Optional[float]]:
            curve: List[Optional[float]] = []
            for g in gens:
                vals = []
                for r in records:
                    hist = r[mode_key]["history"]
                    if g < len(hist) and hist[g].get(metric_key) is not None:
                        vals.append(float(hist[g][metric_key]))
                curve.append(float(np.mean(vals)) if vals else None)
            return curve

        chart_specs = [
            ("validity_comparison.png", "valid_rate", "Validity Rate", "Validity Rate vs. Generation"),
            ("diversity_comparison.png", "diversity_score", "Structural Diversity", "Diversity vs. Generation"),
            ("fitness_comparison.png", "best_fitness", "Best Normalized Fitness", "Best Fitness vs. Generation"),
            ("energy_comparison.png", "min_energy_per_atom", "Min Screening Energy (eV/atom)", "Minimum Potential Energy vs. Generation"),
            ("mutation_strength_vs_generation.png", "mutation_strength", "Mutation Strength", "Mutation Strength vs. Generation"),
            ("unique_candidates_vs_generation.png", "unique_candidates_total", "Cumulative Unique Structures", "Unique Candidates vs. Generation"),
        ]

        for filename, metric_key, ylabel, title in chart_specs:
            try:
                fixed_vals = _mean_curve("fixed_mutation", metric_key)
                adapt_vals = _mean_curve("adaptive_mutation", metric_key)

                fig, ax = plt.subplots(figsize=(7, 4.2))
                fx_x = [g for g, v in zip(gens, fixed_vals) if v is not None]
                fx_y = [v for v in fixed_vals if v is not None]
                ad_x = [g for g, v in zip(gens, adapt_vals) if v is not None]
                ad_y = [v for v in adapt_vals if v is not None]

                if fx_x:
                    ax.plot(fx_x, fx_y, marker="o", linewidth=2, color="#64748b", label="Fixed Mutation")
                if ad_x:
                    ax.plot(ad_x, ad_y, marker="s", linewidth=2.2, color="#2563eb", label="Adaptive Diversity-Aware")

                ax.set_xlabel("Generation")
                ax.set_ylabel(ylabel)
                ax.set_title(title)
                ax.set_xticks(gens)
                ax.grid(True, linestyle="--", alpha=0.35)
                ax.legend()
                fig.tight_layout()
                out_path = self.graphs_dir / filename
                fig.savefig(out_path, dpi=140)
                plt.close(fig)
                generated_files.append(str(out_path))
            except Exception as exc:
                logger.warning("Could not generate chart %s: %s", filename, exc)

        return generated_files
