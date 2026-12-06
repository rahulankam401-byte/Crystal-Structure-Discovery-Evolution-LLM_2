"""CLI runner for crystal structure discovery and fair fixed-vs-adaptive benchmarking."""

from __future__ import annotations

import argparse
import json

from backend.config import settings
from backend.evaluation.benchmark import BenchmarkRunner
from backend.evaluation.metrics import DiscoveryMetrics
from backend.evolution.evolution_engine import EvolutionConfig, EvolutionEngine
from backend.utils.helpers import safe_json_dump
from backend.utils.logging_config import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run evolutionary crystal structure discovery from the command line."
    )
    parser.add_argument(
        "--elements",
        type=str,
        default="",
        help="Chemical elements or composition, e.g., 'Li Fe O'.",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="",
        help="Optional target chemical formula (e.g., SrTiO3, MgO).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="perov_5",
        choices=["mp20", "perov_5", "carbon_24", "matbench_mp_gap"],
        help="Reference dataset to retrieve structural templates from.",
    )
    parser.add_argument("--population", type=int, default=8, help="Population size.")
    parser.add_argument("--generations", type=int, default=4, help="Number of generations.")
    parser.add_argument(
        "--mutation-strength",
        type=float,
        default=1.0,
        help="Initial mutation strength.",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=80,
        help="Maximum candidate evaluation budget.",
    )
    parser.add_argument(
        "--no-adaptive",
        action="store_true",
        help="Disable adaptive mutation (use fixed mutation strength).",
    )
    parser.add_argument(
        "--no-relax",
        action="store_true",
        help="Skip geometry relaxation during evaluation.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run paired Fixed vs. Adaptive Mutation benchmark across default targets.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    setup_logging(level=settings.log_level)
    args = parse_args()

    if args.benchmark:
        runner = BenchmarkRunner()
        report = runner.run_benchmark(
            population_size=args.population,
            generations=args.generations,
            initial_mutation_strength=args.mutation_strength,
            max_candidates=args.max_candidates,
            seed=args.seed,
        )
        print(json.dumps(report["aggregate"], indent=2))
        print(f"Benchmark JSON: {settings.benchmark_dir / 'benchmark_report.json'}")
        print(f"Benchmark CSV:  {settings.benchmark_dir / 'benchmark_summary.csv'}")
        print(f"Charts generated: {len(report['charts'])}")
        return

    elements_query = args.elements.strip()
    target_formula = args.target.strip()
    if not elements_query and not target_formula:
        target_formula = "SrTiO3"
        elements_query = "Sr Ti O"

    engine = EvolutionEngine()
    cfg = EvolutionConfig(
        elements_query=elements_query or target_formula,
        target_formula=target_formula,
        dataset_name=args.dataset,
        population_size=args.population,
        generations=args.generations,
        initial_mutation_strength=args.mutation_strength,
        max_candidates=args.max_candidates,
        adaptive_mutation=not args.no_adaptive,
        relax_candidates=not args.no_relax,
        seed=args.seed,
    )
    result = engine.run(cfg)
    metrics = DiscoveryMetrics.compute(result.all_unique_candidates)
    out = result.to_dict()
    out["metrics"] = metrics
    out_path = settings.metrics_dir / f"{result.run_id}.json"
    safe_json_dump(out, out_path)

    best = result.best_candidate
    print(f"Run ID: {result.run_id} | Backend: {result.backend_used} | LLM: {result.llm_provider_used}")
    if best:
        hull_str = f"{best.e_above_hull:.4f} eV/atom" if best.e_above_hull is not None else "unavailable"
        e_str = f"{best.energy_per_atom:.4f} eV/atom" if best.energy_per_atom is not None else "N/A"
        print(
            f"Best candidate: {best.formula} | Spacegroup: {best.validation.spacegroup_symbol if best.validation else 'P1'} "
            f"| Fitness: {best.fitness:.4f} | E/atom: {e_str} | E_hull: {hull_str}"
        )
    print("Metrics:", json.dumps(metrics, indent=2))
    print(f"Saved run results to {out_path}")


if __name__ == "__main__":
    main()
