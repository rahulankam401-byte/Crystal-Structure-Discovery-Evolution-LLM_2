"""FastAPI route definitions with background job management, CIF/POSCAR downloads, and dataset/benchmark APIs."""

from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pymatgen.core import Composition, Structure

from backend.crystal.crystal_registry import CrystalRegistry

from backend.api.schemas import (
    BenchmarkRequest,
    DiscoveryRequest,
    HealthResponse,
    ScreenStructureRequest,
    ValidateStructureRequest,
)
from backend.config import settings
from backend.crystal.validation import CrystalValidator
from backend.data.dataset_loader import DatasetLoader
from backend.evaluation.benchmark import BenchmarkRunner
from backend.evaluation.metrics import DiscoveryMetrics
from backend.evaluation.model_trainer import CrystalPropertyClassifierTrainer
from backend.evolution.evolution_engine import EvolutionConfig, EvolutionEngine
from backend.screening.chgnet_screening import CHGNetScreener
from backend.screening.relaxation import StructureRelaxer
from backend.screening.stability import StabilityAnalyzer
from backend.utils.helpers import parse_target_elements, safe_json_dump, safe_json_load

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["crystal-discovery"])


class DiscoveryJobManager:
    """Thread-safe in-memory manager for background crystal discovery jobs."""

    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._stop_events: Dict[str, threading.Event] = {}

    def start_job(self, req: DiscoveryRequest) -> str:
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        stop_event = threading.Event()
        with self._lock:
            self._stop_events[job_id] = stop_event
            self._jobs[job_id] = {
                "job_id": job_id,
                "status": "running",
                "current_generation": 0,
                "total_generations": req.generations,
                "progress_percent": 1,
                "stage_detail": "Searching crystal datasets & initializing structures...",
                "evaluated_candidates": 0,
                "expected_candidates": req.population_size * (req.generations + 1),
                "live_best_candidate": None,
                "history": [],
                "error": None,
                "result": None,
            }

        self._executor.submit(self._run_worker, job_id, req, stop_event)
        return job_id

    def _run_worker(
        self,
        job_id: str,
        req: DiscoveryRequest,
        stop_event: threading.Event,
    ) -> None:
        engine = EvolutionEngine()
        cfg = _request_to_config(req)

        def _on_progress(gen_rec: Dict[str, Any]) -> None:
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None:
                    job["current_generation"] = gen_rec["generation"]
                    job["history"].append(gen_rec)

        def _on_status(st_update: Dict[str, Any]) -> None:
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None:
                    job["stage_detail"] = st_update.get("stage_detail", job.get("stage_detail"))
                    job["progress_percent"] = st_update.get("progress_percent", job.get("progress_percent", 0))
                    job["evaluated_candidates"] = st_update.get("evaluated_candidates", job.get("evaluated_candidates", 0))
                    job["expected_candidates"] = st_update.get("expected_candidates", job.get("expected_candidates", 0))
                    if "live_best_candidate" in st_update:
                        job["live_best_candidate"] = st_update["live_best_candidate"]

        try:
            result = engine.run(
                cfg,
                stop_event=stop_event,
                progress_callback=_on_progress,
                status_callback=_on_status,
            )
            metrics = DiscoveryMetrics.compute(result.all_unique_candidates)
            payload = result.to_dict()
            payload["metrics"] = metrics
            payload["job_id"] = job_id
            safe_json_dump(payload, settings.metrics_dir / f"{result.run_id}.json")

            with self._lock:
                job = self._jobs[job_id]
                job["status"] = "stopped" if result.stopped_early else "completed"
                job["progress_percent"] = 100
                job["stage_detail"] = "Discovery complete."
                job["result"] = payload
        except Exception as exc:
            logger.exception("Background discovery job %s failed", job_id)
            with self._lock:
                job = self._jobs[job_id]
                job["status"] = "failed"
                job["error"] = str(exc)

    def get_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return dict(job)

    def stop_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            event = self._stop_events.get(job_id)
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if event is not None:
                event.set()
            return {"job_id": job_id, "stop_requested": True, "status": job["status"]}


job_manager = DiscoveryJobManager()


def _request_to_config(request: DiscoveryRequest) -> EvolutionConfig:
    return EvolutionConfig(
        elements_query=request.elements_query or request.target_formula,
        target_formula=request.target_formula,
        dataset_name=request.dataset_name,
        population_size=request.population_size,
        generations=request.generations,
        initial_mutation_strength=request.initial_mutation_strength,
        mutation_rate=request.mutation_rate,
        crossover_rate=request.crossover_rate,
        adaptive_mutation=request.adaptive_mutation,
        relax_candidates=request.relax_candidates,
        max_candidates=request.max_candidates,
        seed=request.seed,
        export_top_k=request.export_top_k,
        uploaded_cif=request.uploaded_cif,
        reference_material_id=request.reference_material_id,
        reference_crystal_id=request.reference_crystal_id,
        preserve_composition=request.preserve_composition,
    )


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    loader = DatasetLoader()
    screener = CHGNetScreener()
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        screening_backend=screener.active_backend,
        evolution_strategy="Adaptive Diversity-Aware Mutation",
        datasets_available=[d["name"] for d in loader.list_available_datasets()],
    )


@router.get("/models/status")
def get_models_status() -> Dict[str, Any]:
    """Return live status for pretrained CHGNet and the Evolutionary Optimization Engine."""
    screener = CHGNetScreener()
    return {
        "chgnet": {
            **screener.model_metadata,
            "active_backend": screener.active_backend,
        },
        "evolution_engine": {
            "name": "Evolutionary Crystal Discovery + Adaptive Diversity-Aware Mutation",
            "active_operators": "Crystallographic Mutation & Crossover (Pymatgen Validated)",
            "adaptive_sigma_range": [0.25, 2.0],
            "default_population_size": settings.default_population_size,
            "default_generations": settings.default_generations,
            "gemini_disabled": True,
            "cgcnn_removed": True,
        },
    }


@router.get("/datasets")
def list_datasets() -> Dict[str, Any]:
    loader = DatasetLoader()
    return {"datasets": loader.list_available_datasets()}


@router.get("/datasets-summary")
def get_datasets_summary(refresh: bool = False) -> Dict[str, Any]:
    report_path = settings.processed_dir / "dataset_summary_report.json"
    if report_path.exists() and not refresh:
        cached = safe_json_load(report_path)
        if cached.get("splits") and "elements_covered" in cached["splits"][0]:
            return cached
    return DatasetLoader().generate_summary_report(save=True)


_REFERENCE_CACHE: Dict[str, Any] = {"entries": None, "elements": None}


def _get_cached_dataset_catalog(ds_list: tuple[str, ...]) -> tuple[list, set[str]]:
    """Lazily load and fingerprint-deduplicate integrated datasets once for fast interactive queries."""
    from backend.utils.helpers import structure_fingerprint_id

    if (
        ds_list == ("mp20", "perov_5", "carbon_24", "matbench_mp_gap")
        and _REFERENCE_CACHE["entries"] is not None
        and _REFERENCE_CACHE["elements"] is not None
    ):
        return _REFERENCE_CACHE["entries"], _REFERENCE_CACHE["elements"]

    loader = DatasetLoader()
    all_entries = []
    for ds in ds_list:
        split = "all" if ds == "matbench_mp_gap" else "train"
        try:
            all_entries.extend(loader.load_dataset(ds, split=split))
        except Exception as exc:
            if len(ds_list) == 1:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            logger.warning("Skipping dataset %s during reference lookup: %s", ds, exc)

    entries = []
    seen_fps: set[str] = set()
    available_els: set[str] = set()
    for e in all_entries:
        available_els.update(e.elements)
        try:
            fp = e.metadata.get("structure_fingerprint") or structure_fingerprint_id(e.structure)
        except Exception:
            fp = f"{e.dataset_name}:{e.material_id}"
        if fp not in seen_fps:
            seen_fps.add(fp)
            entries.append(e)

    if ds_list == ("mp20", "perov_5", "carbon_24", "matbench_mp_gap"):
        _REFERENCE_CACHE["entries"] = entries
        _REFERENCE_CACHE["elements"] = available_els
    return entries, available_els


@router.get("/references")
def get_compatible_references(
    dataset_name: str = "auto",
    elements_query: str = "",
    target_formula: str = "",
    top_k: int = 12,
) -> Dict[str, Any]:
    """Automatically search across datasets and return compatible reference crystal structures."""
    from backend.data.reference_selector import ReferenceSelector
    from backend.utils.helpers import parse_universal_chemical_input

    ds_list = (
        ("mp20", "perov_5", "carbon_24", "matbench_mp_gap")
        if (not dataset_name or dataset_name.lower() == "auto")
        else (dataset_name,)
    )
    entries, _ = _get_cached_dataset_catalog(ds_list)

    def _serialize_ref(entry, req_set: set[str]) -> Dict[str, Any]:
        cid = f"{entry.dataset_name}__{entry.split}__{entry.material_id}"
        entry_elems = set(entry.elements)
        is_exact = bool(req_set and entry_elems == req_set)
        is_subset = bool(req_set and not is_exact and (entry_elems & req_set))
        match_type = "exact" if is_exact else ("subset" if is_subset else "prototype")
        sg_sym = "P1"
        try:
            sg_sym, _ = entry.structure.get_space_group_info(symprec=0.1)
        except Exception:
            pass
        sites = [
            {
                "species": str(site.specie),
                "frac_coords": [round(float(x), 5) for x in site.frac_coords],
                "coords": [round(float(x), 5) for x in site.coords],
            }
            for site in entry.structure
        ]
        return {
            **entry.to_summary_dict(),
            "crystal_id": cid,
            "spacegroup_symbol": sg_sym,
            "cif": str(entry.structure.to(fmt="cif")),
            "poscar": str(entry.structure.to(fmt="poscar")),
            "sites": sites,
            "is_exact_element_match": is_exact,
            "match_type": match_type,
        }

    raw_el_query = elements_query.strip()
    raw_form_query = target_formula.strip()
    if not raw_el_query and not raw_form_query:
        return {
            "dataset_name": dataset_name or "auto",
            "datasets_searched": list(ds_list),
            "input_type": "empty",
            "parsed_elements": [],
            "requested_elements": [],
            "missing_elements": [],
            "match_mode": "unfiltered",
            "native_match_count": len(entries),
            "notice": "Auto-searched MP-20, Perov-5, Carbon-24, and MatBench MP Gap. Enter any chemical element, element list, or formula.",
            "references": [_serialize_ref(e, set()) for e in entries[:top_k]],
        }

    parsed = parse_universal_chemical_input(raw_el_query, raw_form_query)
    if not parsed["valid"]:
        return {
            "dataset_name": dataset_name or "auto",
            "datasets_searched": list(ds_list),
            "input_type": parsed["input_type"],
            "parsed_elements": parsed["parsed_elements"],
            "requested_elements": parsed["parsed_elements"],
            "missing_elements": [],
            "match_mode": "invalid_input",
            "native_match_count": 0,
            "notice": "; ".join(parsed["errors"]),
            "references": [],
        }

    parsed_elements = parsed["parsed_elements"]
    req_elems = set(parsed_elements)
    report = ReferenceSelector().analyze_references(
        entries=entries,
        target_query=" ".join(parsed_elements),
        target_formula=parsed["effective_formula"] or "",
        top_k=top_k,
    )

    match_cat_map = {
        "exact_composition": "Dataset reference found.",
        "exact_elements": "Dataset reference found.",
        "subset_match": "Dataset reference found.",
        "no_compatible_reference": "No dataset reference found.",
        "unfiltered": "All dataset templates",
    }

    return {
        "dataset_name": dataset_name or "auto",
        "datasets_searched": list(ds_list),
        "input_type": parsed["input_type"],
        "parsed_elements": parsed_elements,
        "effective_formula": parsed["effective_formula"],
        "reduced_formula": parsed["reduced_formula"],
        "integer_formula": parsed["integer_formula"],
        "supercell_atom_count": parsed["supercell_atom_count"],
        "stoichiometric_ratios": parsed["stoichiometric_ratios"],
        "requested_elements": report["requested_elements"],
        "missing_elements": report["missing_elements"],
        "match_mode": report["match_mode"],
        "match_category": match_cat_map.get(report["match_mode"], report["match_mode"]),
        "native_match_count": report["exact_count"],
        "subset_match_count": report["subset_count"],
        "notice": report["notice"],
        "references": [_serialize_ref(r, req_elems) for r in report["references"]],
    }


@router.get("/settings")
def get_runtime_settings() -> Dict[str, Any]:
    """Return safe, non-secret configuration values for the Settings page."""
    from backend.screening.chgnet_config import CHGNetConfig

    chg_cfg = CHGNetConfig()
    return {
        "app_name": "CrystalEvolution AI",
        "backend_app_name": settings.app_name,
        "chgnet": {
            "screening_backend": chg_cfg.backend,
            "checkpoint": chg_cfg.checkpoint_name,
            "device": chg_cfg.device,
            "max_atoms": chg_cfg.max_atoms,
            "max_relaxation_steps": chg_cfg.max_relaxation_steps,
            "relaxation_fmax": chg_cfg.relaxation_fmax,
        },
        "evolution_defaults": {
            "population_size": settings.default_population_size,
            "generations": settings.default_generations,
            "mutation_rate": settings.default_mutation_rate,
            "crossover_rate": settings.default_crossover_rate,
            "random_seed": settings.random_seed,
        },
    }


@router.get("/datasets/{dataset_name}")
def get_dataset_entries(
    dataset_name: str, split: str = "train", limit: int = 25
) -> Dict[str, Any]:
    loader = DatasetLoader()
    try:
        entries, stats = loader.load_dataset_with_stats(dataset_name, split=split, limit=limit)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "dataset_name": dataset_name,
        "split": split,
        "count": len(entries),
        "stats": stats,
        "entries": [
            {**e.to_summary_dict(), "cif": str(e.structure.to(fmt="cif"))}
            for e in entries
        ],
    }


@router.post("/upload-structure")
async def upload_structure(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw_bytes = await file.read()
    try:
        text = raw_bytes.decode("utf-8")
        struct = CrystalValidator.load_structure(text)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse uploaded crystal file: {exc}") from exc

    val = CrystalValidator().validate(struct)
    return {
        "filename": file.filename,
        "formula": struct.composition.reduced_formula,
        "elements": [el.symbol for el in struct.composition.elements],
        "atom_count": len(struct),
        "validation": val.to_dict(),
        "cif": str(struct.to(fmt="cif")),
    }


@router.post("/validate-input")
def validate_discovery_input(request: DiscoveryRequest) -> Dict[str, Any]:
    from pymatgen.core import Element
    from backend.screening.chgnet_model import CHGNetModelManager
    from backend.utils.helpers import parse_universal_chemical_input

    parsed = parse_universal_chemical_input(request.elements_query, request.target_formula)
    errors: List[str] = list(parsed["errors"])
    warnings: List[str] = []
    parsed_elements: List[str] = list(parsed["parsed_elements"])

    parsed_formula_info: Optional[Dict[str, Any]] = None
    if parsed["effective_formula"]:
        parsed_formula_info = {
            "input": parsed["effective_formula"],
            "reduced_formula": parsed["reduced_formula"],
            "integer_formula": parsed["integer_formula"],
            "supercell_atom_count": parsed["supercell_atom_count"],
            "stoichiometric_ratios": parsed["stoichiometric_ratios"],
        }

    if request.uploaded_cif:
        try:
            CrystalValidator.load_structure(request.uploaded_cif)
        except Exception as exc:
            errors.append(f"Invalid uploaded CIF: {exc}")

    # Separate checks: (1) chemical validity, (2) dataset reference coverage,
    # (3) ordered crystal generation capability, (4) CHGNet compatibility
    missing_from_datasets: List[str] = []
    if parsed_elements and not errors:
        _, available_els = _get_cached_dataset_catalog(
            ("mp20", "perov_5", "carbon_24", "matbench_mp_gap")
        )
        missing_from_datasets = sorted(set(parsed_elements) - available_els)

    if not parsed["generation_supported"] and parsed["generation_limitation"]:
        warnings.append(parsed["generation_limitation"])

    unsupported_chgnet: List[str] = []
    for sym in parsed_elements:
        try:
            if Element(sym).Z > CHGNetModelManager.MAX_ATOMIC_NUMBER:
                unsupported_chgnet.append(sym)
        except Exception:
            pass
    chgnet_atom_exceeded = (
        parsed["supercell_atom_count"] is not None
        and parsed["supercell_atom_count"] > CHGNetModelManager().config.max_atoms
    )
    if unsupported_chgnet:
        warnings.append(
            f"CHGNet unsupported for requested elements ({', '.join(unsupported_chgnet)}): "
            f"CHGNet v0.3.0 supports atomic numbers Z=1–{CHGNetModelManager.MAX_ATOMIC_NUMBER}. "
            f"Energy prediction and relaxation will be skipped without fabricating values."
        )
    elif chgnet_atom_exceeded:
        warnings.append(
            f"Rationalized cell has {parsed['supercell_atom_count']} atoms, exceeding CHGNet max_atoms={CHGNetModelManager().config.max_atoms}; CHGNet evaluation will be skipped."
        )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "input_type": parsed["input_type"],
        "parsed_elements": parsed_elements,
        "parsed_formula": parsed_formula_info,
        "chemical_validity": {
            "valid": len(errors) == 0,
            "input_type": parsed["input_type"],
            "errors": errors,
        },
        "dataset_support": {
            "missing_elements": missing_from_datasets,
            "all_present_in_datasets": len(missing_from_datasets) == 0,
        },
        "generation_support": {
            "supported": parsed["generation_supported"],
            "limitation": parsed["generation_limitation"],
            "integer_formula": parsed["integer_formula"],
            "supercell_atom_count": parsed["supercell_atom_count"],
        },
        "chgnet_support": {
            "supported": len(unsupported_chgnet) == 0 and not chgnet_atom_exceeded,
            "unsupported_elements": unsupported_chgnet,
            "max_atomic_number": CHGNetModelManager.MAX_ATOMIC_NUMBER,
        },
    }


@router.post("/discover")
def run_discovery(request: DiscoveryRequest) -> Dict[str, Any]:
    engine = EvolutionEngine()
    cfg = _request_to_config(request)
    try:
        result = engine.run(cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Discovery run failed")
        raise HTTPException(status_code=500, detail=f"Discovery failed: {exc}") from exc

    metrics = DiscoveryMetrics.compute(result.all_unique_candidates)
    payload = result.to_dict()
    payload["metrics"] = metrics
    safe_json_dump(payload, settings.metrics_dir / f"{result.run_id}.json")
    return payload


@router.post("/discover/start")
def start_discovery_job(request: DiscoveryRequest) -> Dict[str, Any]:
    # Validate inputs eagerly before launching background thread
    check = validate_discovery_input(request)
    if not check["valid"]:
        raise HTTPException(status_code=400, detail="; ".join(check["errors"]))
    job_id = job_manager.start_job(request)
    return {"job_id": job_id, "status": "running", "total_generations": request.generations}


@router.get("/discover/status/{job_id}")
def get_discovery_status(job_id: str) -> Dict[str, Any]:
    job = job_manager.get_status(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return job


@router.post("/discover/stop/{job_id}")
def stop_discovery_job(job_id: str) -> Dict[str, Any]:
    res = job_manager.stop_job(job_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return res


@router.get("/discover/candidates/{job_id}")
def get_job_candidates(job_id: str) -> Dict[str, Any]:
    job = job_manager.get_status(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    result = job.get("result")
    if not result:
        return {"job_id": job_id, "status": job["status"], "candidates": []}
    return {
        "job_id": job_id,
        "status": job["status"],
        "candidates": result.get("top_candidates", []),
    }


@router.get("/discover/metrics/{job_id}")
def get_job_metrics(job_id: str) -> Dict[str, Any]:
    job = job_manager.get_status(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    result = job.get("result")
    return {
        "job_id": job_id,
        "status": job["status"],
        "history": job.get("history", []),
        "metrics": result.get("metrics") if result else None,
    }


@router.post("/validate")
def validate_structure(request: ValidateStructureRequest) -> Dict[str, Any]:
    try:
        struct = CrystalValidator.load_structure(request.cif)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid structure input: {exc}") from exc

    validator = CrystalValidator()
    res = validator.validate(
        struct,
        allowed_elements=request.allowed_elements,
        expected_formula=request.expected_formula,
        preserve_stoichiometry=request.preserve_stoichiometry,
    )
    return res.to_dict()


@router.post("/screen")
def screen_structure(request: ScreenStructureRequest) -> Dict[str, Any]:
    try:
        struct = CrystalValidator.load_structure(request.cif)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid structure input: {exc}") from exc

    screener = CHGNetScreener()
    relax_info = None
    target_struct = struct
    if request.relax:
        relaxer = StructureRelaxer(screener=screener)
        relax_res = relaxer.relax(struct)
        target_struct = relax_res.relaxed_structure
        relax_info = relax_res.to_dict()

    screen_res = screener.predict(target_struct)
    stability = StabilityAnalyzer().analyze(target_struct, screen_res.energy_per_atom)
    return {
        "formula": target_struct.composition.reduced_formula,
        "screening": screen_res.to_dict(),
        "stability": stability.to_dict(),
        "relaxation": relax_info,
        "cif": str(target_struct.to(fmt="cif")),
    }


@router.post("/benchmark")
def run_benchmark(request: BenchmarkRequest) -> Dict[str, Any]:
    runner = BenchmarkRunner()
    targets: Optional[List[Dict[str, str]]] = None
    if request.targets:
        targets = [t.model_dump() for t in request.targets]
    try:
        report = runner.run_benchmark(
            targets=targets,
            population_size=request.population_size,
            generations=request.generations,
            initial_mutation_strength=request.initial_mutation_strength,
            max_candidates=request.max_candidates,
            seed=request.seed,
        )
    except Exception as exc:
        logger.exception("Benchmark failed")
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {exc}") from exc
    return report


@router.get("/results")
def list_saved_results() -> Dict[str, Any]:
    metric_files = sorted(settings.metrics_dir.glob("run_*.json"), reverse=True)[:15]
    runs = []
    for path in metric_files:
        try:
            data = safe_json_load(path)
            runs.append(
                {
                    "run_id": data.get("run_id", path.stem),
                    "target_formula": data.get("target_formula"),
                    "dataset_name": data.get("dataset_name"),
                    "adaptive_mutation": data.get("adaptive_mutation"),
                    "metrics": data.get("metrics"),
                    "history": data.get("history"),
                    "energy_distribution": data.get("energy_distribution", []),
                    "best_candidate": data.get("best_candidate"),
                    "top_candidates": data.get("top_candidates", []),
                    "runtime_seconds": data.get("runtime_seconds"),
                    "backend_used": data.get("backend_used"),
                    "chgnet_metadata": data.get("chgnet_metadata"),
                    "total_candidates_evaluated": data.get("total_candidates_evaluated"),
                    "unique_candidates_count": data.get("unique_candidates_count"),
                    "cache_hits": data.get("cache_hits"),
                }
            )
        except Exception:
            continue

    benchmark_file = settings.benchmark_dir / "benchmark_report.json"
    benchmark = safe_json_load(benchmark_file) if benchmark_file.exists() else None
    cif_files = [p.name for p in sorted(settings.cif_dir.glob("*.cif"), reverse=True)[:30]]
    poscar_files = [p.name for p in sorted(settings.poscar_dir.glob("*.vasp"), reverse=True)[:30]]
    graph_files = [p.name for p in sorted(settings.graphs_dir.glob("*.png"))]
    return {
        "recent_runs": runs,
        "latest_benchmark": benchmark,
        "cif_files": cif_files,
        "poscar_files": poscar_files,
        "graph_files": graph_files,
    }


@router.get("/results/cif/{filename}", response_class=PlainTextResponse)
def download_cif(filename: str) -> str:
    safe_name = filename.replace("/", "").replace("\\", "")
    cif_path = settings.cif_dir / safe_name
    if not cif_path.exists():
        raise HTTPException(status_code=404, detail="CIF file not found")
    return cif_path.read_text(encoding="utf-8")


@router.get("/results/poscar/{filename}", response_class=PlainTextResponse)
def download_poscar(filename: str) -> str:
    safe_name = filename.replace("/", "").replace("\\", "")
    poscar_path = settings.poscar_dir / safe_name
    if not poscar_path.exists():
        raise HTTPException(status_code=404, detail="POSCAR file not found")
    return poscar_path.read_text(encoding="utf-8")


@router.get("/results/graphs/{filename}")
def get_graph_image(filename: str) -> FileResponse:
    safe_name = filename.replace("/", "").replace("\\", "")
    graph_path = settings.graphs_dir / safe_name
    if not graph_path.exists():
        raise HTTPException(status_code=404, detail="Graph file not found")
    return FileResponse(str(graph_path), media_type="image/png")


@router.get("/model-evaluation")
def get_model_evaluation() -> Dict[str, Any]:
    report_path = settings.metrics_dir / "classifier_evaluation.json"
    if report_path.exists():
        return safe_json_load(report_path)
    return CrystalPropertyClassifierTrainer().train_and_evaluate()


@router.post("/model-evaluation/train")
def train_auxiliary_model() -> Dict[str, Any]:
    return CrystalPropertyClassifierTrainer().train_and_evaluate()


@router.get("/crystals")
def list_crystals(
    category: str = "all",
    search: str = "",
    limit: int = 120,
) -> Dict[str, Any]:
    """List reference and generated crystals across MP-20, Perov-5, Carbon-24, MatBench, and generated runs."""
    registry = CrystalRegistry()
    crystals = registry.list_crystals(category=category, search=search, limit=limit)
    return {"category": category, "count": len(crystals), "crystals": crystals}


@router.get("/crystals/{crystal_id}")
def get_crystal_detail(crystal_id: str) -> Dict[str, Any]:
    """Retrieve complete crystal metadata, coordinates, lattice, CIF, and POSCAR by crystal_id."""
    registry = CrystalRegistry()
    detail = registry.get_crystal(crystal_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Crystal '{crystal_id}' not found.")
    return detail


@router.get("/crystals/{crystal_id}/structure")
def get_crystal_structure(crystal_id: str) -> Dict[str, Any]:
    """Retrieve crystallographic geometry, CIF, and POSCAR for 3D viewer loading."""
    registry = CrystalRegistry()
    detail = registry.get_crystal(crystal_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Crystal '{crystal_id}' not found.")
    return {
        "crystal_id": detail["crystal_id"],
        "formula": detail["formula"],
        "elements": detail["elements"],
        "atom_count": detail["atom_count"],
        "spacegroup_symbol": detail["spacegroup_symbol"],
        "spacegroup_number": detail["spacegroup_number"],
        "lattice": detail["lattice"],
        "sites": detail["sites"],
        "cif": detail["cif"],
        "poscar": detail["poscar"],
    }


@router.get("/crystals/{crystal_id}/preview")
def get_crystal_preview(crystal_id: str) -> Response:
    """Render a real SVG 3D unit-cell preview directly from Pymatgen atomic coordinates."""
    registry = CrystalRegistry()
    detail = registry.get_crystal(crystal_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Crystal '{crystal_id}' not found.")
    try:
        struct = Structure.from_str(detail["cif"], fmt="cif")
        svg = registry.render_svg_preview(struct)
        return Response(content=svg, media_type="image/svg+xml")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Preview generation failed: {exc}") from exc


@router.get("/crystals/{crystal_id}/download/cif", response_class=PlainTextResponse)
def download_crystal_cif(crystal_id: str) -> Response:
    """Download CIF file for any reference or generated crystal_id."""
    registry = CrystalRegistry()
    detail = registry.get_crystal(crystal_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Crystal '{crystal_id}' not found.")
    filename = f"{detail['formula']}_{crystal_id.replace('__', '_')}.cif"
    return Response(
        content=detail["cif"],
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/crystals/{crystal_id}/download/poscar", response_class=PlainTextResponse)
def download_crystal_poscar(crystal_id: str) -> Response:
    """Download VASP POSCAR file for any reference or generated crystal_id."""
    registry = CrystalRegistry()
    detail = registry.get_crystal(crystal_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Crystal '{crystal_id}' not found.")
    filename = f"{detail['formula']}_{crystal_id.replace('__', '_')}.vasp"
    return Response(
        content=detail["poscar"],
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

