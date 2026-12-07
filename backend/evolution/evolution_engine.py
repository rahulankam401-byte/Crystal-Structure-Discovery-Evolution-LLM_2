"""End-to-end evolutionary crystal structure discovery engine with budget and cancellation support."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from pymatgen.core import Composition, Element, Structure

from backend.config import settings
from backend.crystal.structure_export import StructureExporter
from backend.crystal.structure_generator import CrystalStructureGenerator
from backend.crystal.structure_modifier import CrystalStructureModifier
from backend.crystal.validation import CrystalValidator
from backend.data.dataset_loader import DatasetEntry, DatasetLoader
from backend.data.reference_selector import ReferenceSelector
from backend.evolution.adaptive_mutation import AdaptiveMutationController
from backend.evolution.crossover import CrystalCrossover
from backend.evolution.diversity import DiversityCalculator
from backend.evolution.fitness import FitnessEvaluator
from backend.evolution.mutation import CrystalMutator
from backend.evolution.population import CandidateIndividual, Population
from backend.evolution.selection import ParentSelector
from backend.llm.modification_proposer import ModificationProposer
from backend.screening.chgnet_model import CHGNetModelManager
from backend.screening.chgnet_screening import CHGNetScreener
from backend.screening.relaxation import StructureRelaxer
from backend.screening.stability import StabilityAnalyzer
from backend.utils.helpers import (
    parse_element_symbols_only,
    parse_target_elements,
    parse_universal_chemical_input,
    set_global_seed,
    validate_formula_against_elements,
)

logger = logging.getLogger(__name__)


@dataclass
class EvolutionConfig:
    """Hyperparameters and runtime constraints for a discovery run."""

    elements_query: str = ""
    target_formula: str = ""
    dataset_name: str = "auto"
    population_size: int = settings.default_population_size
    generations: int = settings.default_generations
    initial_mutation_strength: float = 1.0
    mutation_rate: float = 0.45
    crossover_rate: float = settings.default_crossover_rate
    adaptive_mutation: bool = True
    relax_candidates: bool = True
    elite_count: int = 2
    max_candidates: int = 120
    screening_backend: str = settings.screening_backend
    seed: int = settings.random_seed
    export_top_k: int = 15
    uploaded_cif: Optional[str] = None
    reference_material_id: Optional[str] = None
    reference_crystal_id: Optional[str] = None
    preserve_composition: bool = True


@dataclass
class EvolutionResult:
    """Full output of an evolutionary crystal discovery run."""

    run_id: str
    config: EvolutionConfig
    best_candidate: Optional[CandidateIndividual]
    top_candidates: List[CandidateIndividual]
    all_unique_candidates: List[CandidateIndividual]
    history: List[Dict[str, Any]]
    runtime_seconds: float
    backend_used: str
    llm_provider_used: str
    total_candidates_evaluated: int
    cache_hits: int
    stopped_early: bool = False
    reference_ids: List[str] = field(default_factory=list)
    parsed_elements: List[str] = field(default_factory=list)
    selected_reference: Optional[Dict[str, Any]] = None
    request_parameters: Dict[str, Any] = field(default_factory=dict)
    compatibility_report: Dict[str, Any] = field(default_factory=dict)
    processing_report: Dict[str, Any] = field(default_factory=dict)
    operator_metadata: Dict[str, Any] = field(default_factory=dict)
    chgnet_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        query_label = self.config.target_formula or " ".join(self.parsed_elements) or self.config.elements_query
        return {
            "run_id": self.run_id,
            "elements_query": self.config.elements_query,
            "parsed_elements": self.parsed_elements,
            "target_formula": query_label,
            "requested_formula": self.config.target_formula,
            "dataset_name": self.config.dataset_name,
            "adaptive_mutation": self.config.adaptive_mutation,
            "initial_mutation_strength": self.config.initial_mutation_strength,
            "population_size": self.config.population_size,
            "generations": self.config.generations,
            "max_candidates": self.config.max_candidates,
            "total_candidates_evaluated": self.total_candidates_evaluated,
            "unique_candidates_count": sum(1 for c in self.all_unique_candidates if c.is_valid),
            "failed_candidates_count": sum(1 for c in self.all_unique_candidates if not c.is_valid),
            "cache_hits": self.cache_hits,
            "stopped_early": self.stopped_early,
            "runtime_seconds": round(self.runtime_seconds, 3),
            "backend_used": self.backend_used,
            "operator_metadata": self.operator_metadata,
            "chgnet_metadata": self.chgnet_metadata,
            "reference_ids": self.reference_ids,
            "selected_reference": self.selected_reference,
            "request_parameters": self.request_parameters,
            "compatibility_report": self.compatibility_report,
            "processing_report": self.processing_report,
            "energy_distribution": [
                {
                    "candidate_id": c.candidate_id,
                    "formula": c.formula,
                    "energy_per_atom": round(float(c.energy_per_atom), 5),
                    "fitness": round(float(c.fitness), 5),
                    "generation": c.generation,
                }
                for c in self.all_unique_candidates
                if c.is_valid and c.energy_per_atom is not None
            ],
            "best_candidate": self.best_candidate.to_summary_dict() if self.best_candidate else None,
            "top_candidates": [c.to_summary_dict() for c in self.top_candidates],
            "history": self.history,
        }


class EvolutionEngine:
    """Orchestrates reference retrieval, generation, screening, and adaptive evolution."""

    def __init__(
        self,
        dataset_loader: Optional[DatasetLoader] = None,
        reference_selector: Optional[ReferenceSelector] = None,
        exporter: Optional[StructureExporter] = None,
    ) -> None:
        self.dataset_loader = dataset_loader or DatasetLoader()
        self.reference_selector = reference_selector or ReferenceSelector()
        self.exporter = exporter or StructureExporter()

    def run(
        self,
        config: EvolutionConfig,
        initial_structures: Optional[Sequence[Structure]] = None,
        references_override: Optional[Sequence[DatasetEntry]] = None,
        stop_event: Optional[threading.Event] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        status_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> EvolutionResult:
        """Execute crystal discovery with deduplication, budget enforcement, and telemetry."""
        t0 = time.perf_counter()
        set_global_seed(config.seed)
        rng = np.random.default_rng(config.seed)
        run_id = f"run_{int(time.time())}_{config.seed}"

        parsed = parse_universal_chemical_input(
            config.elements_query, config.target_formula
        )
        if not parsed["valid"]:
            raise ValueError("; ".join(parsed["errors"]))
        if not parsed["generation_supported"]:
            raise ValueError(
                parsed["generation_limitation"]
                or "Requested composition cannot be represented as a bounded periodic crystal."
            )

        allowed_elements = parsed["parsed_elements"]
        effective_target_formula = parsed["effective_formula"] or ""
        raw_query = (effective_target_formula or " ".join(allowed_elements)).strip()

        expected_formula: Optional[str] = parsed["reduced_formula"]
        preserve_stoich = bool(expected_formula) and config.preserve_composition
        parsed_formula_info: Optional[Dict[str, Any]] = (
            {
                "input": effective_target_formula,
                "reduced_formula": parsed["reduced_formula"],
                "integer_formula": parsed["integer_formula"],
                "supercell_atom_count": parsed["supercell_atom_count"],
                "stoichiometric_ratios": parsed["stoichiometric_ratios"],
            }
            if expected_formula
            else None
        )

        uploaded_struct: Optional[Structure] = None
        if config.uploaded_cif:
            uploaded_struct = CrystalValidator.load_structure(config.uploaded_cif)

        # 1. Load reference dataset(s) & select compatible templates (unless overridden for fair A/B tests)
        ref_analysis: Dict[str, Any] = {
            "match_mode": "override" if references_override is not None else "unknown",
            "missing_elements": [],
            "notice": "",
        }
        chosen_entry: Optional[DatasetEntry] = None
        if references_override is not None:
            references = list(references_override)
        else:
            entries: List[DatasetEntry] = []
            ds_list = (
                ("mp20", "perov_5", "carbon_24", "matbench_mp_gap")
                if config.dataset_name == "auto"
                else (config.dataset_name,)
            )
            for ds_name in ds_list:
                sp = "all" if ds_name == "matbench_mp_gap" else "train"
                try:
                    entries.extend(self.dataset_loader.load_dataset(ds_name, split=sp))
                except Exception as exc:
                    logger.warning("Dataset load warning for %s: %s", ds_name, exc)

            # Deduplicate entries by structural fingerprint while preserving provenance
            dedup_entries: List[DatasetEntry] = []
            seen_ref_fps: set[str] = set()
            for e in entries:
                fp = e.metadata.get("structure_fingerprint") or str(e.material_id)
                if fp not in seen_ref_fps:
                    seen_ref_fps.add(fp)
                    dedup_entries.append(e)

            ref_analysis = self.reference_selector.analyze_references(
                entries=dedup_entries,
                target_query=" ".join(allowed_elements),
                target_formula=effective_target_formula,
                top_k=min(8, max(3, config.population_size // 2)),
            )
            references = ref_analysis["references"]

            # Prioritize user-selected reference_crystal_id or reference_material_id
            if config.reference_crystal_id:
                from backend.crystal.crystal_registry import CrystalRegistry

                detail = CrystalRegistry(self.dataset_loader).get_crystal(config.reference_crystal_id)
                if detail and detail.get("cif"):
                    try:
                        ref_struct = Structure.from_str(detail["cif"], fmt="cif")
                        chosen_entry = DatasetEntry(
                            material_id=str(detail.get("material_id") or config.reference_crystal_id),
                            formula=str(detail["formula"]),
                            structure=ref_struct,
                            dataset_name=str(detail.get("source") or "selected"),
                            split=str(detail.get("split") or "train"),
                        )
                        references = [chosen_entry] + [
                            r for r in references if r.material_id != chosen_entry.material_id
                        ]
                    except Exception as exc:
                        logger.warning("Could not parse reference_crystal_id %s: %s", config.reference_crystal_id, exc)
            elif config.reference_material_id:
                chosen = [e for e in dedup_entries if e.material_id == config.reference_material_id]
                if chosen:
                    chosen_entry = chosen[0]
                    references = chosen + [r for r in references if r.material_id != config.reference_material_id]
        ref_structures: List[Structure] = [r.structure for r in references]
        ref_ids = [r.material_id for r in references]
        lead_ref = chosen_entry or (references[0] if references else None)
        selected_reference_summary: Optional[Dict[str, Any]] = (
            {
                "crystal_id": config.reference_crystal_id
                or f"{lead_ref.dataset_name}__{lead_ref.split}__{lead_ref.material_id}",
                "material_id": lead_ref.material_id,
                "formula": lead_ref.formula,
                "atom_count": len(lead_ref.structure),
                "dataset_name": lead_ref.dataset_name,
                "selection_mode": "user_selected" if chosen_entry else "auto_selected",
                "match_mode": ref_analysis.get("match_mode"),
                "missing_elements": ref_analysis.get("missing_elements", []),
                "notice": ref_analysis.get("notice", ""),
            }
            if lead_ref is not None
            else {
                "crystal_id": None,
                "material_id": None,
                "formula": None,
                "atom_count": 0,
                "dataset_name": config.dataset_name,
                "selection_mode": "prototype_synthesis",
                "match_mode": ref_analysis.get("match_mode", "no_compatible_reference"),
                "missing_elements": ref_analysis.get("missing_elements", []),
                "notice": ref_analysis.get("notice", ""),
            }
        )

        # 2. Initialize subsystems
        validator = CrystalValidator()
        generator = CrystalStructureGenerator(seed=config.seed, validator=validator)
        screener = CHGNetScreener(backend=config.screening_backend, use_cache=True)
        relaxer = StructureRelaxer(
            screener=screener,
            max_steps=settings.max_relaxation_steps,
            fmax=settings.relaxation_fmax,
            use_cache=True,
        )
        stability = StabilityAnalyzer()
        diversity_calc = DiversityCalculator()
        evaluator = FitnessEvaluator(
            validator=validator,
            screener=screener,
            relaxer=relaxer,
            stability_analyzer=stability,
            relax_candidates=config.relax_candidates,
            allowed_elements=allowed_elements,
            expected_formula=expected_formula,
            preserve_stoichiometry=preserve_stoich,
        )
        modifier = CrystalStructureModifier(seed=config.seed)
        proposer = ModificationProposer(
            modifier=modifier,
            validator=validator,
            seed=config.seed,
        )
        mutator = CrystalMutator(modifier=modifier, proposer=proposer)
        crossover = CrystalCrossover(seed=config.seed)
        selector = ParentSelector(seed=config.seed)
        adaptive_ctrl = AdaptiveMutationController(
            initial_strength=config.initial_mutation_strength,
            base_rate=config.mutation_rate,
            enabled=config.adaptive_mutation,
        )

        # 3. Initial population (Generation 0)
        # Generate distinct structures WITHOUT hiding Pymatgen rejections, then admit ONLY validated candidates.
        # Never duplicate structures to pad an underfilled population.
        gen_attempted_count = 0
        gen_duplicate_skipped = 0
        gen_failed_attempts: List[str] = []
        gen_strategies: List[str] = []

        if initial_structures is not None:
            init_structs = [s.copy() for s in initial_structures[: config.population_size]]
            gen_attempted_count = len(init_structs)
            gen_strategies = ["custom_initial_structures"]
        else:
            gen_report = generator.generate_initial_population(
                target_formula=effective_target_formula,
                elements_query=" ".join(allowed_elements),
                references=references,
                num_candidates=config.population_size,
                uploaded_structure=uploaded_struct,
                validate_inside=False,
            )
            init_structs = gen_report.structures
            gen_attempted_count = gen_report.attempted_count
            gen_duplicate_skipped = gen_report.duplicate_skipped_count
            gen_failed_attempts = list(gen_report.failed_attempts)
            gen_strategies = list(gen_report.strategies_applied)

        raw_init_pop = Population(
            [
                CandidateIndividual.from_structure(
                    s,
                    generation=0,
                    origin="seed_template",
                    operation="init",
                    mutation_strength=config.initial_mutation_strength,
                    rationale="Initial reference/prototype crystal",
                )
                for s in init_structs
            ]
        )

        seen_fingerprints: set[str] = set()
        all_unique: Dict[str, CandidateIndividual] = {}
        total_evaluated = 0
        expected_total = min(config.max_candidates, config.population_size * (config.generations + 1))
        history: List[Dict[str, Any]] = []
        stopped_early = False
        init_rejection_reasons: List[str] = list(gen_failed_attempts)

        def _emit_status(detail: str, eval_done: int, gen_idx: int, live_best: Optional[CandidateIndividual] = None) -> None:
            if not status_callback:
                return
            pct = min(99, max(2, int(round(100.0 * eval_done / max(1, expected_total)))))
            payload: Dict[str, Any] = {
                "stage_detail": detail,
                "evaluated_candidates": eval_done,
                "expected_candidates": expected_total,
                "progress_percent": pct,
                "current_generation": gen_idx,
            }
            if live_best is not None and live_best.is_valid:
                payload["live_best_candidate"] = live_best.to_summary_dict()
            status_callback(payload)

        _emit_status(
            f"Generated {len(raw_init_pop)} initial structure(s); validating & screening with CHGNet...",
            0,
            0,
        )

        if len(raw_init_pop) > 0:
            self._evaluate_population(
                raw_init_pop,
                evaluator,
                diversity_calc,
                ref_structures,
                on_candidate=lambda idx, tot, ind: _emit_status(
                    f"Gen 0/{config.generations}: evaluating initial candidate {idx}/{tot}",
                    idx,
                    0,
                ),
            )
            total_evaluated += len(raw_init_pop)
            for ind in raw_init_pop.individuals:
                seen_fingerprints.add(ind.fingerprint)
                all_unique[ind.fingerprint] = ind
                if not ind.is_valid and ind.validation and ind.validation.reasons:
                    init_rejection_reasons.extend(ind.validation.reasons[:2])

        # Strictly admit ONLY Pymatgen-validated initial candidates into the active evolutionary population
        valid_init = [ind for ind in raw_init_pop.individuals if ind.is_valid]
        population = Population(valid_init)

        init_underfilled_reason: Optional[str] = None
        if len(valid_init) == 0:
            if not init_rejection_reasons:
                init_rejection_reasons.append(
                    f"No valid crystal structure passed Pymatgen crystallographic validation for '{raw_query}'."
                )
            init_underfilled_reason = init_rejection_reasons[0]
        elif len(valid_init) < config.population_size:
            rejected_cnt = len(raw_init_pop) - len(valid_init)
            init_underfilled_reason = (
                f"Initialized {len(valid_init)} distinct Pymatgen-validated candidate(s) "
                f"(requested {config.population_size}; {rejected_cnt} failed Pymatgen validation, "
                f"{gen_duplicate_skipped} duplicate(s) excluded). No duplicate padding applied."
            )

        if len(population) > 0:
            population.sort_by_fitness()

            div_score = diversity_calc.population_diversity(population.individuals)
            valid_rate = len(population.valid_individuals()) / max(1, len(raw_init_pop))
            mut_state = adaptive_ctrl.update(validity_rate=valid_rate, diversity_score=div_score)

            gen0_record = self._build_generation_record(
                generation=0,
                population=population,
                diversity_score=div_score,
                mutation_rate=mut_state.mutation_rate,
                mutation_strength=mut_state.mutation_strength,
                regime=mut_state.regime,
                unique_total=len(all_unique),
                evaluated_total=total_evaluated,
            )
            history.append(gen0_record)
            if progress_callback:
                progress_callback(gen0_record)
            valid_top = population.valid_individuals()
            _emit_status(
                f"Gen 0/{config.generations} complete ({len(valid_top)} valid initial candidates)",
                total_evaluated,
                0,
                valid_top[0] if valid_top else None,
            )

        # 4. Evolutionary loop bounded by generation count, candidate budget, and stop_event
        total_gens = config.generations if len(population) > 0 else 0
        for gen in range(1, total_gens + 1):
            if stop_event is not None and stop_event.is_set():
                stopped_early = True
                break
            if total_evaluated >= config.max_candidates:
                break

            remaining_budget = max(0, config.max_candidates - total_evaluated)
            offspring_target = min(config.population_size, remaining_budget)
            offspring: List[CandidateIndividual] = []
            current_pop = population.individuals
            if not current_pop:
                break
            attempts = 0
            max_attempts = offspring_target * 4

            while len(offspring) < offspring_target and attempts < max_attempts:
                attempts += 1
                if rng.random() < config.crossover_rate and len(current_pop) >= 2:
                    parents = selector.tournament_select(current_pop, num_parents=2)
                    if len(parents) < 2:
                        continue
                    child = crossover.crossover(parents[0], parents[1], generation=gen)
                    child.operation = "crossover"
                    child.mutation_strength = mut_state.mutation_strength
                    if rng.random() < mut_state.mutation_rate:
                        child = mutator.mutate(
                            child,
                            target_formula=raw_query,
                            generation=gen,
                            diversity_score=div_score,
                            validity_rate=valid_rate,
                            mutation_strength=mut_state.mutation_strength,
                            allowed_elements=allowed_elements,
                            preserve_composition=preserve_stoich or config.preserve_composition,
                        )
                else:
                    picked = selector.tournament_select(current_pop, num_parents=1)
                    if not picked:
                        break
                    parent = picked[0]
                    child = mutator.mutate(
                        parent,
                        target_formula=raw_query,
                        generation=gen,
                        diversity_score=div_score,
                        validity_rate=valid_rate,
                        mutation_strength=mut_state.mutation_strength,
                        allowed_elements=allowed_elements,
                        preserve_composition=preserve_stoich or config.preserve_composition,
                    )

                # Prevent duplicate structures from filling the population
                if child.fingerprint in seen_fingerprints and attempts < max_attempts - 1:
                    continue
                seen_fingerprints.add(child.fingerprint)
                offspring.append(child)

            if not offspring:
                break

            offspring_pop = Population(offspring)
            base_eval = total_evaluated
            self._evaluate_population(
                offspring_pop,
                evaluator,
                diversity_calc,
                ref_structures,
                on_candidate=lambda idx, tot, ind: _emit_status(
                    f"Gen {gen}/{config.generations}: evaluating offspring {idx}/{tot}",
                    base_eval + idx,
                    gen,
                ),
            )
            total_evaluated += len(offspring_pop)

            for ind in offspring_pop.individuals:
                fp = ind.fingerprint
                if fp not in all_unique or ind.fitness > all_unique[fp].fitness:
                    all_unique[fp] = ind

            combined = Population(population.individuals + offspring_pop.individuals)
            combined.deduplicate()
            survivors = selector.select_survivors(
                combined.individuals,
                target_size=config.population_size,
                elite_count=config.elite_count,
            )
            population = Population(survivors)
            population.sort_by_fitness()

            div_score = diversity_calc.population_diversity(population.individuals)
            valid_rate = len(population.valid_individuals()) / max(1, len(population))
            mut_state = adaptive_ctrl.update(validity_rate=valid_rate, diversity_score=div_score)

            gen_rec = self._build_generation_record(
                generation=gen,
                population=population,
                diversity_score=div_score,
                mutation_rate=mut_state.mutation_rate,
                mutation_strength=mut_state.mutation_strength,
                regime=mut_state.regime,
                unique_total=len(all_unique),
                evaluated_total=total_evaluated,
            )
            history.append(gen_rec)
            if progress_callback:
                progress_callback(gen_rec)
            valid_top = population.valid_individuals()
            _emit_status(
                f"Gen {gen}/{config.generations} complete ({len(all_unique)} unique structures)",
                total_evaluated,
                gen,
                valid_top[0] if valid_top else None,
            )

        # 5. Rank valid/successful candidates across all generations and export top-k
        # Invalid or failed candidates are tracked separately and excluded from top_candidates.
        unique_list = sorted(all_unique.values(), key=lambda c: c.fitness, reverse=True)
        successful_list = [c for c in unique_list if c.is_valid]
        failed_list = [c for c in unique_list if not c.is_valid]
        top_k = successful_list[: max(1, config.export_top_k)]

        for cand in top_k:
            cand.export_paths = self.exporter.export_structure(
                cand.structure,
                candidate_id=cand.candidate_id,
                metadata={
                    "fitness": cand.fitness,
                    "energy_per_atom": cand.energy_per_atom,
                    "e_above_hull": cand.e_above_hull,
                    "e_hull_status": cand.e_hull_status,
                    "generation": cand.generation,
                    "operation": cand.operation,
                    "mutation_strength": cand.mutation_strength,
                },
            )

        runtime = time.perf_counter() - t0
        op_meta = proposer.telemetry()

        relax_deltas = [
            float(c.relaxation_comparison["energy_delta_per_atom"])
            for c in unique_list
            if c.relaxation_comparison and c.relaxation_comparison.get("energy_delta_per_atom") is not None
        ]
        relax_forces = [
            float(c.max_force)
            for c in unique_list
            if c.max_force is not None and c.relaxation_status in ("converged", "max_steps_reached")
        ]
        relax_term_reasons = list(
            dict.fromkeys(
                str(c.relaxation_comparison["termination_reason"])
                for c in unique_list
                if c.relaxation_comparison and c.relaxation_comparison.get("termination_reason")
            )
        )[:4]
        screened_count = sum(
            1 for c in unique_list if c.screening is not None and c.screening.is_compatible
        )
        incompatible_count = sum(
            1 for c in unique_list if c.screening is not None and not c.screening.is_compatible
        )
        unsupported_species = sorted(
            {
                el
                for el in allowed_elements
                if Element(el).Z > CHGNetModelManager.MAX_ATOMIC_NUMBER
            }
        )
        relaxed_count = sum(
            1
            for c in unique_list
            if c.relaxation_status in ("converged", "max_steps_reached", "failed")
        )
        relaxed_ok_count = sum(
            1 for c in unique_list if c.relaxation_status == "converged"
        )
        chgnet_notice = None
        if unsupported_species or incompatible_count > 0:
            chgnet_notice = (
                f"CHGNet unsupported for requested elements ({', '.join(unsupported_species) or 'structure species'}): "
                f"CHGNet v0.3.0 supports atomic numbers Z=1–{CHGNetModelManager.MAX_ATOMIC_NUMBER}. "
                f"Energy prediction and relaxation were skipped for {incompatible_count} candidate(s) without fabricating values."
            )
        chgnet_meta = {
            **screener.model_metadata,
            "active_backend": screener.active_backend,
            "screening_count": screened_count,
            "incompatible_count": incompatible_count,
            "unsupported_elements": unsupported_species,
            "evaluation_notice": chgnet_notice,
            "cache_hits": screener.cache_hits,
            "cache_misses": screener.cache_misses,
            "relaxation_count": relaxed_count,
            "relaxation_converged_count": relaxed_ok_count,
            "relaxation_success_rate": (
                round(relaxed_ok_count / relaxed_count, 4) if relaxed_count > 0 else None
            ),
        }

        request_parameters = {
            "elements_query": config.elements_query,
            "input_type": parsed["input_type"],
            "parsed_elements": allowed_elements,
            "target_formula": effective_target_formula or None,
            "dataset_name": config.dataset_name,
            "reference_crystal_id": config.reference_crystal_id,
            "population_size": config.population_size,
            "generations": config.generations,
            "initial_mutation_strength": config.initial_mutation_strength,
            "mutation_strategy": (
                "Adaptive Diversity-Aware Mutation"
                if config.adaptive_mutation
                else "Fixed Mutation"
            ),
            "adaptive_mutation": config.adaptive_mutation,
            "seed": config.seed,
        }
        compatibility_report = {
            "reference_match_mode": ref_analysis.get("match_mode"),
            "missing_from_datasets": ref_analysis.get("missing_elements", []),
            "reference_notice": ref_analysis.get("notice", ""),
            "chgnet_supported": len(unsupported_species) == 0,
            "chgnet_unsupported_elements": unsupported_species,
            "chgnet_notice": chgnet_notice,
        }

        if uploaded_struct is not None:
            generation_method_used = "uploaded_cif_seed_adaptation"
        elif not references:
            generation_method_used = "de_novo_composition_constrained_prototype_synthesis"
        elif ref_analysis.get("match_mode") in ("exact_composition", "exact_elements"):
            generation_method_used = "reference_seed_adaptation_and_evolution"
        else:
            generation_method_used = "subset_template_substitution_and_prototype_synthesis"

        status_counts: Dict[str, int] = {}
        for c in unique_list:
            status_counts[c.relaxation_status] = status_counts.get(c.relaxation_status, 0) + 1

        converged_count = sum(1 for c in unique_list if c.relaxation_status == "converged")
        not_converged_count = sum(
            1 for c in unique_list if c.relaxation_status == "max_steps_reached"
        )
        failed_relax_count = sum(1 for c in unique_list if c.relaxation_status == "failed")
        not_attempted_count = sum(
            1
            for c in unique_list
            if c.relaxation_status
            not in ("converged", "max_steps_reached", "failed")
        )
        attempted_relax_count = converged_count + not_converged_count + failed_relax_count

        if attempted_relax_count > 0:
            parts = [f"{converged_count} / {attempted_relax_count} converged"]
            if not_converged_count > 0:
                parts.append(f"{not_converged_count} not converged")
            if failed_relax_count > 0:
                parts.append(f"{failed_relax_count} failed")
            if not_attempted_count > 0:
                parts.append(f"{not_attempted_count} not attempted")
            relax_summary = f"{parts[0]} ({', '.join(parts[1:])})" if len(parts) > 1 else parts[0]
        else:
            relax_summary = f"0 attempted ({not_attempted_count} not attempted)"

        valid_unique = successful_list
        eval_failed_count = sum(
            1
            for c in unique_list
            if c.screening is not None and getattr(c.screening, "evaluation_failed", False)
        )
        eval_error_msgs = list(
            dict.fromkeys(
                str(c.screening.error_message)
                for c in unique_list
                if c.screening is not None and getattr(c.screening, "error_message", None)
            )
        )[:5]
        relax_error_msgs = list(
            dict.fromkeys(
                str(c.relaxation_comparison["termination_reason"])
                for c in unique_list
                if c.relaxation_status == "failed"
                and c.relaxation_comparison
                and c.relaxation_comparison.get("termination_reason")
            )
        )[:5]
        invalid_reasons = list(init_rejection_reasons)
        for c in failed_list:
            if c.validation and c.validation.reasons:
                invalid_reasons.extend(c.validation.reasons[:2])

        failure_reasons: List[str] = []
        if chgnet_notice:
            failure_reasons.append(chgnet_notice)
        if eval_failed_count > 0:
            failure_reasons.append(
                f"CHGNet evaluation failed on {eval_failed_count} candidate(s); no energies were fabricated."
            )
        if not valid_unique:
            failure_reasons.append(
                "Generation failed: no valid crystal structure passed Pymatgen validation."
            )

        energy_eval_status = (
            "failed"
            if eval_failed_count > 0 and screened_count == 0
            else "skipped_unsupported_species"
            if incompatible_count > 0 and screened_count == 0
            else "partially_evaluated"
            if (incompatible_count > 0 or eval_failed_count > 0)
            else "evaluated"
            if screened_count > 0
            else "not_run"
        )

        status_message = (
            "Generation failed."
            if not valid_unique
            else "CHGNet unsupported for requested elements."
            if unsupported_species
            else "Generation successful."
        )
        ref_match_mode = ref_analysis.get("match_mode")
        reference_status_label = (
            "Dataset reference found."
            if references and ref_match_mode in ("exact_composition", "exact_elements", "subset_match")
            else "No dataset reference found."
        )

        pipeline_stages = [
            {
                "stage": "Dataset reference found." if references else "No dataset reference found.",
                "status": "completed",
                "detail": ref_analysis.get("notice") or reference_status_label,
            },
            {
                "stage": "Initial structures generated." if len(init_structs) > 0 else "Generation failed.",
                "status": "completed" if len(init_structs) > 0 else "failed",
                "detail": f"{len(init_structs)} distinct structure(s) generated from {gen_attempted_count} attempt(s)",
            },
            {
                "stage": "Pymatgen validation completed.",
                "status": "completed" if len(valid_unique) > 0 else "failed",
                "detail": f"{len(valid_unique)} / {len(unique_list)} candidate(s) passed Pymatgen validation",
            },
            {
                "stage": (
                    "CHGNet unsupported for requested elements."
                    if unsupported_species
                    else "CHGNet evaluation completed."
                    if screened_count > 0
                    else "CHGNet evaluation failed."
                    if eval_failed_count > 0
                    else "CHGNet evaluation skipped (no valid structures)."
                ),
                "status": (
                    "skipped"
                    if unsupported_species or (screened_count == 0 and eval_failed_count == 0)
                    else "failed"
                    if eval_failed_count > 0 and screened_count == 0
                    else "completed"
                ),
                "detail": f"{screened_count} evaluated by CHGNet; {relax_summary}",
            },
            {
                "stage": "Generation successful." if valid_unique else "Generation failed.",
                "status": "completed" if valid_unique else "failed",
                "detail": f"{len(valid_unique)} valid candidate(s) ready" if valid_unique else "; ".join(invalid_reasons[:2]),
            },
        ]

        processing_report = {
            "status_outcome": "success" if valid_unique else "generation_failed",
            "status_message": status_message,
            "reference_status": reference_status_label,
            "pipeline_stages": pipeline_stages,
            "initial_population": {
                "requested_population_size": config.population_size,
                "attempted_count": gen_attempted_count,
                "generated_count": len(init_structs),
                "pymatgen_passed_count": len(valid_init),
                "actual_population_size": len(valid_init),
                "duplicate_skipped_count": gen_duplicate_skipped,
                "strategies_applied": gen_strategies,
                "underfilled": len(valid_init) < config.population_size,
                "underfilled_reason": init_underfilled_reason,
            },
            "input_elements": allowed_elements,
            "parsed_formula": parsed_formula_info,
            "reference_search_result": {
                "datasets_searched": ["mp20", "perov_5", "carbon_24", "matbench_mp_gap"]
                if config.dataset_name == "auto"
                else [config.dataset_name],
                "references_found": len(references),
                "match_mode": ref_analysis.get("match_mode"),
                "missing_elements": ref_analysis.get("missing_elements", []),
                "selected_reference": selected_reference_summary,
                "notice": ref_analysis.get("notice", ""),
            },
            "reference_compatibility": (
                "none_found"
                if not references
                else ref_analysis.get("match_mode", "compatible")
            ),
            "generation_method_used": generation_method_used,
            "pymatgen_validation": {
                "valid_count": len(valid_unique),
                "invalid_count": len(failed_list),
                "valid_rate": round(len(valid_unique) / max(1, len(unique_list)), 4),
                "sample_rejection_reasons": list(dict.fromkeys(invalid_reasons))[:5],
            },
            "chgnet_compatibility": {
                "supported": len(unsupported_species) == 0,
                "max_atomic_number": CHGNetModelManager.MAX_ATOMIC_NUMBER,
                "unsupported_elements": unsupported_species,
                "compatible_candidates": screened_count,
                "incompatible_candidates": incompatible_count,
                "evaluation_failed_candidates": eval_failed_count,
                "notice": chgnet_notice,
            },
            "energy_evaluation_status": energy_eval_status,
            "energy_backend": screener.active_backend,
            "relaxation_status": {
                "status_counts": status_counts,
                "relaxation_count": attempted_relax_count,
                "converged_count": converged_count,
                "not_converged_count": not_converged_count,
                "failed_count": failed_relax_count,
                "not_attempted_count": not_attempted_count,
                "summary": relax_summary,
                "fmax_threshold": relaxer.fmax,
                "max_steps_limit": relaxer.max_steps,
                "mean_energy_delta_per_atom": round(float(np.mean(relax_deltas)), 5) if relax_deltas else None,
                "median_final_max_force": round(float(np.median(relax_forces)), 4) if relax_forces else None,
                "termination_reasons": relax_term_reasons,
                "error_messages": relax_error_msgs or eval_error_msgs,
                "converged_rate": (
                    round(converged_count / attempted_relax_count, 4)
                    if attempted_relax_count > 0
                    else 0.0
                ),
            },
            "generated_candidates_count": len(valid_unique),
            "failed_candidates_count": len(failed_list),
            "operator_summary": {
                "mutation_strategy": request_parameters["mutation_strategy"],
                "operator_proposals": op_meta.get("proposal_count", 0),
                "operator_accepted": op_meta.get("successful_proposals", 0),
                "operator_rejected": op_meta.get("rejected_proposals", 0),
                "acceptance_rate": op_meta.get("successful_proposal_rate"),
            },
            "fitness_summary": {
                "formula": successful_list[0].fitness_formula if successful_list else "—",
                "weights": successful_list[0].fitness_weights if successful_list else {},
                "terms_used": list(successful_list[0].fitness_components.keys()) if successful_list else [],
                "chgnet_included": bool(successful_list and "energy_score" in successful_list[0].fitness_components),
                "e_hull_included": bool(successful_list and "hull_score" in successful_list[0].fitness_components),
            },
            "failure_reasons": failure_reasons,
        }

        return EvolutionResult(
            run_id=run_id,
            config=config,
            best_candidate=successful_list[0] if successful_list else None,
            top_candidates=top_k,
            all_unique_candidates=unique_list,
            history=history,
            runtime_seconds=runtime,
            backend_used=screener.active_backend,
            llm_provider_used="crystallographic_operators",
            total_candidates_evaluated=total_evaluated,
            cache_hits=screener.cache_hits,
            stopped_early=stopped_early,
            reference_ids=ref_ids,
            parsed_elements=allowed_elements,
            selected_reference=selected_reference_summary,
            request_parameters=request_parameters,
            compatibility_report=compatibility_report,
            processing_report=processing_report,
            operator_metadata=op_meta,
            chgnet_metadata=chgnet_meta,
        )

    @staticmethod
    def _evaluate_population(
        population: Population,
        evaluator: FitnessEvaluator,
        diversity_calc: DiversityCalculator,
        ref_structures: List[Structure],
        on_candidate: Optional[Callable[[int, int, CandidateIndividual], None]] = None,
    ) -> None:
        novelties = diversity_calc.novelty_scores(population.individuals, ref_structures)
        total = len(population.individuals)
        for idx, (ind, nov) in enumerate(zip(population.individuals, novelties), start=1):
            evaluator.evaluate(ind, novelty_score=nov)
            if on_candidate is not None:
                on_candidate(idx, total, ind)

    @staticmethod
    def _build_generation_record(
        generation: int,
        population: Population,
        diversity_score: float,
        mutation_rate: float,
        mutation_strength: float,
        regime: str,
        unique_total: int,
        evaluated_total: int,
    ) -> Dict[str, Any]:
        valid = population.valid_individuals()
        fitnesses = [c.fitness for c in population.individuals]
        energies = [c.energy_per_atom for c in valid if c.energy_per_atom is not None]
        relaxed_ok = [c for c in valid if c.relaxation_status == "converged"]

        return {
            "generation": generation,
            "population_size": len(population),
            "valid_count": len(valid),
            "valid_rate": round(len(valid) / max(1, len(population)), 4),
            "relaxation_success_rate": round(len(relaxed_ok) / max(1, len(valid)), 4)
            if valid
            else 0.0,
            "best_fitness": round(float(max(fitnesses)) if fitnesses else 0.0, 5),
            "mean_fitness": round(float(np.mean(fitnesses)) if fitnesses else 0.0, 5),
            "min_energy_per_atom": round(float(min(energies)), 5) if energies else None,
            "mean_energy_per_atom": round(float(np.mean(energies)), 5) if energies else None,
            "diversity_score": round(float(diversity_score), 4),
            "mutation_rate": round(float(mutation_rate), 4),
            "mutation_strength": round(float(mutation_strength), 4),
            "adaptive_regime": regime,
            "unique_candidates_total": unique_total,
            "evaluated_total": evaluated_total,
        }
