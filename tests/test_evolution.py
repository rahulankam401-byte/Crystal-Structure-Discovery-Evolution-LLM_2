"""Tests for normalized fitness, diversity, adaptive mutation regimes, evolution loop, and API."""

import threading

from fastapi.testclient import TestClient
from pymatgen.core import Lattice, Structure

from backend.evolution.adaptive_mutation import AdaptiveMutationController
from backend.evolution.diversity import DiversityCalculator
from backend.evolution.evolution_engine import EvolutionConfig, EvolutionEngine
from backend.evolution.fitness import FitnessEvaluator
from backend.evolution.population import CandidateIndividual
from backend.main import app


def test_adaptive_mutation_all_regimes_and_bounds():
    ctrl = AdaptiveMutationController(
        initial_strength=1.0,
        min_strength=0.25,
        max_strength=2.0,
        low_validity_threshold=0.65,
        high_validity_threshold=0.85,
        low_diversity_threshold=0.25,
        good_diversity_threshold=0.40,
        enabled=True,
    )
    # 1. Low validity -> dampen mutation strength
    s_low_val = ctrl.update(validity_rate=0.40, diversity_score=0.30)
    assert s_low_val.regime == "low_validity_dampen"
    assert s_low_val.mutation_strength < 1.0

    # 2. High validity & low diversity -> boost mutation strength
    prev = s_low_val.mutation_strength
    s_low_div = ctrl.update(validity_rate=0.95, diversity_score=0.10)
    assert s_low_div.regime == "low_diversity_boost"
    assert s_low_div.mutation_strength > prev

    # 3. Good validity & good diversity -> moderately refine
    prev2 = s_low_div.mutation_strength
    s_good = ctrl.update(validity_rate=0.90, diversity_score=0.55)
    assert s_good.regime == "good_exploit_refine"
    assert s_good.mutation_strength < prev2
    assert 0.25 <= s_good.mutation_strength <= 2.0

    # Fixed mutation remains strictly constant
    fixed = AdaptiveMutationController(initial_strength=0.8, enabled=False)
    sf = fixed.update(validity_rate=0.2, diversity_score=0.05)
    assert sf.regime == "fixed"
    assert sf.mutation_strength == 0.8


def test_normalized_fitness_and_diversity():
    valid = Structure(
        Lattice.cubic(4.15),
        ["Mg", "O"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    invalid = Structure(
        Lattice.cubic(4.0),
        ["Si", "Si"],
        [[0.01, 0.0, 0.0], [0.99, 0.0, 0.0]],
    )

    evaluator = FitnessEvaluator(relax_candidates=False)
    ind_valid = CandidateIndividual.from_structure(valid)
    ind_invalid = CandidateIndividual.from_structure(invalid)

    evaluator.evaluate(ind_valid, novelty_score=0.5)
    evaluator.evaluate(ind_invalid, novelty_score=0.5)

    assert ind_valid.is_valid
    assert 0.0 <= ind_valid.fitness <= 1.0
    assert ind_valid.e_above_hull is None
    assert ind_valid.e_hull_status == "unavailable"
    assert not ind_invalid.is_valid
    assert ind_invalid.fitness < 0.0
    assert ind_invalid.relaxation_status == "skipped_invalid"

    div = DiversityCalculator().population_diversity([ind_valid, ind_invalid])
    assert 0.0 <= div <= 1.0


def test_evolution_engine_budget_and_stop():
    engine = EvolutionEngine()
    cfg = EvolutionConfig(
        elements_query="Sr Ti O",
        target_formula="SrTiO3",
        dataset_name="perov_5",
        population_size=5,
        generations=4,
        initial_mutation_strength=1.0,
        adaptive_mutation=True,
        relax_candidates=True,
        max_candidates=10,
        seed=42,
        export_top_k=2,
    )
    result = engine.run(cfg)
    assert result.best_candidate is not None
    assert result.best_candidate.is_valid
    assert result.total_candidates_evaluated <= 10
    assert len(result.all_unique_candidates) >= 1
    assert "mutation_strength" in result.history[0]
    assert "valid_rate" in result.history[0]

    # Stop event should terminate cleanly after generation 0
    stop = threading.Event()
    stop.set()
    stopped_res = engine.run(cfg, stop_event=stop)
    assert stopped_res.stopped_early
    assert len(stopped_res.history) == 1


def test_fastapi_endpoints():
    import time

    client = TestClient(app)
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "CrystalEvolution AI" in root_resp.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    models_status = client.get("/api/models/status")
    assert models_status.status_code == 200
    ms = models_status.json()
    assert "chgnet" in ms and "evolution_engine" in ms and "ml_model" not in ms and "llm" not in ms
    assert "checkpoint" in ms["chgnet"]

    datasets = client.get("/api/datasets")
    assert datasets.status_code == 200
    assert len(datasets.json()["datasets"]) == 4

    summary = client.get("/api/datasets-summary?refresh=true")
    assert summary.status_code == 200
    assert summary.json()["total_datasets"] == 4
    assert "elements_covered" in summary.json()["splits"][0]

    refs = client.get("/api/references?dataset_name=mp20&elements_query=Li+Fe+O")
    assert refs.status_code == 200
    assert "references" in refs.json() and "notice" in refs.json()

    cfg_resp = client.get("/api/settings")
    assert cfg_resp.status_code == 200
    assert cfg_resp.json()["app_name"] == "CrystalEvolution AI"

    # Input validation: valid and invalid cases
    v_ok = client.post(
        "/api/validate-input",
        json={"elements_query": "Li Fe O", "target_formula": "LiFeO2", "dataset_name": "mp20"},
    )
    assert v_ok.status_code == 200
    assert v_ok.json()["valid"] is True

    v_bad = client.post(
        "/api/validate-input",
        json={"elements_query": "XxYy", "dataset_name": "mp20"},
    )
    assert v_bad.status_code == 200
    assert v_bad.json()["valid"] is False

    # Upload CIF structure + invalid upload -> 400
    cif_bytes = Structure(Lattice.cubic(4.15), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]).to(fmt="cif").encode("utf-8")
    up_ok = client.post("/api/upload-structure", files={"file": ("mgo.cif", cif_bytes, "text/plain")})
    assert up_ok.status_code == 200
    assert up_ok.json()["formula"] == "MgO"

    up_bad = client.post("/api/upload-structure", files={"file": ("bad.cif", b"NOT_A_CIF", "text/plain")})
    assert up_bad.status_code == 400

    # Background job start -> status -> candidates & metrics
    start_resp = client.post(
        "/api/discover/start",
        json={
            "elements_query": "Mg O",
            "target_formula": "MgO",
            "dataset_name": "mp20",
            "population_size": 4,
            "generations": 2,
            "adaptive_mutation": True,
            "relax_candidates": False,
        },
    )
    assert start_resp.status_code == 200
    job_id = start_resp.json()["job_id"]

    status_body = None
    for _ in range(40):
        st = client.get(f"/api/discover/status/{job_id}")
        assert st.status_code == 200
        status_body = st.json()
        if status_body["status"] in ("completed", "stopped", "failed"):
            break
        time.sleep(0.1)

    assert status_body is not None
    assert status_body["status"] == "completed"
    assert status_body["result"]["best_candidate"] is not None
    assert "proposal_count" in status_body["result"]["operator_metadata"]
    assert "screening_count" in status_body["result"]["chgnet_metadata"]
    assert "relaxation_count" in status_body["result"]["chgnet_metadata"]

    cands = client.get(f"/api/discover/candidates/{job_id}")
    assert cands.status_code == 200
    assert len(cands.json()["candidates"]) >= 1

    mets = client.get(f"/api/discover/metrics/{job_id}")
    assert mets.status_code == 200
    assert mets.json()["metrics"] is not None

    # 404 checks for nonexistent job / artifact
    assert client.get("/api/discover/status/nonexistent").status_code == 404
    assert client.get("/api/results/cif/does_not_exist.cif").status_code == 404
    assert client.get("/api/results/poscar/does_not_exist.vasp").status_code == 404


def test_crystal_gallery_view_previews_and_downloads():
    client = TestClient(app)

    # Check all categories + verify distinct crystals per source
    expected_categories = [
        ("mp20", "Si"),
        ("perov_5", "BaTiO3"),
        ("carbon_24", "C"),
        ("matbench_mp_gap", "Si"),
    ]
    seen_formulas = []
    for cat, _ in expected_categories:
        list_resp = client.get(f"/api/crystals?category={cat}&limit=5")
        assert list_resp.status_code == 200
        crystals = list_resp.json()["crystals"]
        assert len(crystals) >= 1
        cid = crystals[0]["crystal_id"]

        detail = client.get(f"/api/crystals/{cid}")
        assert detail.status_code == 200
        d = detail.json()
        assert d["crystal_id"] == cid
        assert len(d["sites"]) == d["atom_count"]
        seen_formulas.append((cid, d["formula"]))

        struct_resp = client.get(f"/api/crystals/{cid}/structure")
        assert struct_resp.status_code == 200
        assert "cif" in struct_resp.json()

        prev_resp = client.get(f"/api/crystals/{cid}/preview")
        assert prev_resp.status_code == 200
        assert "image/svg+xml" in prev_resp.headers["content-type"]
        assert "<svg" in prev_resp.text

        cif_dl = client.get(f"/api/crystals/{cid}/download/cif")
        assert cif_dl.status_code == 200
        assert "_cell_length_a" in cif_dl.text

        poscar_dl = client.get(f"/api/crystals/{cid}/download/poscar")
        assert poscar_dl.status_code == 200
        assert "direct" in poscar_dl.text.lower() or "cartesian" in poscar_dl.text.lower()

    # Generated candidates category
    gen_list = client.get("/api/crystals?category=generated&limit=5")
    assert gen_list.status_code == 200
    gen_crystals = gen_list.json()["crystals"]
    assert len(gen_crystals) >= 1
    gcid = gen_crystals[0]["crystal_id"]
    gdetail = client.get(f"/api/crystals/{gcid}")
    assert gdetail.status_code == 200
    assert gdetail.json()["source_type"] == "generated"
    assert client.get(f"/api/crystals/{gcid}/preview").status_code == 200
    assert client.get(f"/api/crystals/{gcid}/download/cif").status_code == 200
    assert client.get(f"/api/crystals/{gcid}/download/poscar").status_code == 200

    # Invalid crystal ID must return 404 with clear error detail
    bad = client.get("/api/crystals/invalid_crystal_999")
    assert bad.status_code == 404
    assert "not found" in bad.json()["detail"].lower()
    assert client.get("/api/crystals/invalid_crystal_999/preview").status_code == 404


def test_fair_benchmark_generates_csv_json_and_all_six_charts(tmp_path):
    from pathlib import Path
    from backend.evaluation.benchmark import BenchmarkRunner

    runner = BenchmarkRunner(
        benchmark_dir=tmp_path / "bench",
        graphs_dir=tmp_path / "graphs",
    )
    report = runner.run_benchmark(
        targets=[{"target_formula": "MgO", "dataset_name": "mp20"}],
        population_size=4,
        generations=2,
        seed=42,
    )
    assert report["fair_protocol"]["shared_initial_population"] is True
    assert (tmp_path / "bench" / "benchmark_report.json").exists()
    assert (tmp_path / "bench" / "benchmark_summary.csv").exists()
    assert len(report["charts"]) == 6
    for chart_path in report["charts"]:
        assert Path(chart_path).exists()


def test_auto_multi_dataset_references_and_validation_and_modes():
    client = TestClient(app)

    # 1. Auto multi-dataset reference search across MP-20, Perov-5, Carbon-24, MatBench MP Gap
    refs_resp = client.get("/api/references?dataset_name=auto&elements_query=Sr+Ti+O")
    assert refs_resp.status_code == 200
    payload = refs_resp.json()
    assert payload["dataset_name"] == "auto"
    assert set(payload["datasets_searched"]) == {"mp20", "perov_5", "carbon_24", "matbench_mp_gap"}
    assert len(payload["references"]) >= 1
    first_ref = payload["references"][0]
    for required_key in ("crystal_id", "formula", "atom_count", "dataset_name", "cif", "poscar", "lattice_parameters", "sites"):
        assert required_key in first_ref
    assert first_ref["is_exact_element_match"] is True

    # 2. Formula vs elements mismatch must be rejected
    mismatch = client.post(
        "/api/validate-input",
        json={"elements_query": "Li Fe O", "target_formula": "SrTiO3"},
    )
    assert mismatch.status_code == 200
    assert mismatch.json()["valid"] is False
    assert len(mismatch.json()["errors"]) >= 1

    # 3. Evolution engine works cleanly in both Fixed and Adaptive modes with auto dataset & reference_crystal_id
    engine = EvolutionEngine()
    for adaptive_flag in (False, True):
        cfg = EvolutionConfig(
            elements_query="Sr Ti O",
            target_formula="SrTiO3",
            dataset_name="auto",
            reference_crystal_id=first_ref["crystal_id"],
            population_size=4,
            generations=2,
            initial_mutation_strength=1.0,
            adaptive_mutation=adaptive_flag,
            relax_candidates=False,
            max_candidates=12,
            seed=42,
            export_top_k=2,
        )
        res = engine.run(cfg)
        assert res.best_candidate is not None
        assert res.best_candidate.is_valid
        assert len(res.history) >= 2
        if not adaptive_flag:
            assert all(h["adaptive_regime"] == "fixed" for h in res.history)
        else:
            assert any(h["adaptive_regime"] != "fixed" for h in res.history)


def test_periodic_table_parsing_all_elements_and_chgnet_limit():
    from backend.utils.helpers import parse_elements_detailed

    # Case-insensitive & deduplication
    els, bad = parse_elements_detailed("li fe li o")
    assert els == ["Li", "Fe", "O"]
    assert bad == []

    # Invalid symbol reporting
    els2, bad2 = parse_elements_detailed("Xx Ab O")
    assert els2 == ["O"]
    assert bad2 == ["Xx", "Ab"]

    client = TestClient(app)
    # Valid non-dataset & non-CHGNet element (Am, Z=95) accepted by input validation with honest warning
    val_am = client.post(
        "/api/validate-input",
        json={"elements_query": "Am O"},
    )
    assert val_am.status_code == 200
    body = val_am.json()
    assert body["valid"] is True
    assert body["parsed_elements"] == ["Am", "O"]
    assert body["chgnet_support"]["supported"] is False
    assert "Am" in body["chgnet_support"]["unsupported_elements"]

    # Engine handles Z>94 honestly without fabricating CHGNet energy
    engine = EvolutionEngine()
    res_am = engine.run(
        EvolutionConfig(
            elements_query="Am O",
            dataset_name="auto",
            population_size=3,
            generations=1,
            adaptive_mutation=True,
            relax_candidates=True,
            max_candidates=6,
            seed=42,
        )
    )
    assert res_am.best_candidate is not None
    assert res_am.best_candidate.is_valid is True
    assert res_am.best_candidate.energy_per_atom is None
    assert res_am.best_candidate.relaxation_status == "unsupported_chgnet"
    assert "Am" in res_am.chgnet_metadata["unsupported_elements"]
    assert res_am.request_parameters["parsed_elements"] == ["Am", "O"]

    # Universal formula input directly in primary Chemical Elements field (no duplicate entry)
    val_formula_in_el = client.post(
        "/api/validate-input",
        json={"elements_query": "SO4Cl2"},
    )
    assert val_formula_in_el.status_code == 200
    f_body = val_formula_in_el.json()
    assert f_body["valid"] is True
    assert f_body["input_type"] == "chemical_formula"
    assert f_body["parsed_elements"] == ["S", "O", "Cl"]
    assert f_body["parsed_formula"]["reduced_formula"] == "S(ClO2)2"

    # Case-insensitive compact and spaced-stoichiometry inputs work seamlessly
    for q_in, exp_els, exp_red in (
        ("nacl", ["Na", "Cl"], "NaCl"),
        ("Nacl", ["Na", "Cl"], "NaCl"),
        ("lifeo2", ["Li", "Fe", "O"], "LiFeO2"),
        ("cacl2", ["Ca", "Cl"], "CaCl2"),
        ("Ca Cl 2", ["Ca", "Cl"], "CaCl2"),
        ("CO", ["C", "O"], "CO"),
    ):
        r_ci = client.post("/api/validate-input", json={"elements_query": q_in}).json()
        assert r_ci["valid"] is True
        assert r_ci["parsed_elements"] == exp_els
        assert r_ci["parsed_formula"]["reduced_formula"] == exp_red

    # Preserve exact element Co vs formula CO
    r_co = client.post("/api/validate-input", json={"elements_query": "Co"}).json()
    assert r_co["valid"] is True
    assert r_co["input_type"] == "element"
    assert r_co["parsed_elements"] == ["Co"]

    # Decimal and parenthesized formulas accepted & supercell integer size computed
    val_dec = client.post(
        "/api/validate-input",
        json={"elements_query": "La0.7Sr0.3MnO3"},
    )
    assert val_dec.status_code == 200
    dec_body = val_dec.json()
    assert dec_body["valid"] is True
    assert dec_body["input_type"] == "chemical_formula"
    assert dec_body["parsed_elements"] == ["La", "Sr", "Mn", "O"]
    assert dec_body["generation_support"]["supported"] is True
    assert dec_body["generation_support"]["supercell_atom_count"] == 50

    # Too-large decimal denominator reports honest supercell limitation
    val_big_dec = client.post(
        "/api/validate-input",
        json={"elements_query": "La0.67Sr0.33MnO3"},
    )
    assert val_big_dec.status_code == 200
    assert val_big_dec.json()["valid"] is True
    assert val_big_dec.json()["generation_support"]["supported"] is False

    # Conflicting dual-field formulas must be rejected
    val_conflict = client.post(
        "/api/validate-input",
        json={"elements_query": "CaCl2", "target_formula": "NaCl"},
    )
    assert val_conflict.status_code == 200
    assert val_conflict.json()["valid"] is False

    # Valid S O Cl + SO4Cl2 passes and extracts stoichiometric ratios
    val_socl = client.post(
        "/api/validate-input",
        json={"elements_query": "s o cl", "target_formula": "SO4Cl2"},
    )
    assert val_socl.status_code == 200
    socl_body = val_socl.json()
    assert socl_body["valid"] is True
    assert socl_body["parsed_elements"] == ["S", "O", "Cl"]
    assert socl_body["parsed_formula"]["reduced_formula"] == "S(ClO2)2"

    # Zero-overlap system (W Se) must NEVER return unrelated dataset references
    refs_wse = client.get("/api/references?dataset_name=auto&elements_query=W+Se")
    assert refs_wse.status_code == 200
    wse_data = refs_wse.json()
    assert wse_data["match_mode"] == "no_compatible_reference"
    assert wse_data["references"] == []
    assert wse_data["missing_elements"] == ["Se", "W"]

    # De novo generation works cleanly for formula entered directly in elements_query ('WSe2')
    res_wse = engine.run(
        EvolutionConfig(
            elements_query="WSe2",
            dataset_name="auto",
            population_size=3,
            generations=1,
            adaptive_mutation=True,
            relax_candidates=False,
            max_candidates=6,
            seed=42,
        )
    )
    pr = res_wse.processing_report
    assert pr["input_elements"] == ["W", "Se"]
    assert pr["parsed_formula"]["reduced_formula"] == "WSe2"
    assert pr["reference_compatibility"] == "none_found"
    assert pr["generation_method_used"] == "de_novo_composition_constrained_prototype_synthesis"
    assert pr["chgnet_compatibility"]["supported"] is True
    assert pr["energy_evaluation_status"] == "evaluated"
    assert pr["generated_candidates_count"] >= 3
    assert res_wse.best_candidate.formula == "WSe2"


def test_no_foreign_references_and_exact_structure_consistency():
    client = TestClient(app)

    # SO4Cl2 must NEVER select BaTiO3 (mp-2998) or any foreign-element crystal as a reference
    refs_so4cl2 = client.get("/api/references?dataset_name=auto&elements_query=SO4Cl2").json()
    assert refs_so4cl2["match_mode"] == "no_compatible_reference"
    assert refs_so4cl2["references"] == []

    # CaCl2 has no foreign-element-free reference either
    refs_cacl2 = client.get("/api/references?dataset_name=auto&elements_query=CaCl2").json()
    assert refs_cacl2["match_mode"] == "no_compatible_reference"
    assert refs_cacl2["references"] == []

    # LiFeO2 only accepts references whose elements are strictly a subset of {Li, Fe, O}
    refs_lifeo2 = client.get("/api/references?dataset_name=auto&elements_query=LiFeO2").json()
    assert refs_lifeo2["match_mode"] == "subset_match"
    for r in refs_lifeo2["references"]:
        assert set(r["elements"]).issubset({"Li", "Fe", "O"})

    # Verify de novo generation, formula, elements, atom count, CIF, and POSCAR consistency for SO4Cl2 & CaCl2
    engine = EvolutionEngine()
    for formula_in, expected_red, expected_atoms, expected_els in (
        ("CaCl2", "CaCl2", 3, {"Ca", "Cl"}),
        ("SO4Cl2", "S(ClO2)2", 7, {"S", "O", "Cl"}),
    ):
        res_dn = engine.run(
            EvolutionConfig(
                elements_query=formula_in,
                dataset_name="auto",
                population_size=4,
                generations=1,
                adaptive_mutation=True,
                relax_candidates=False,
                max_candidates=8,
                seed=42,
            )
        )
        assert res_dn.selected_reference["crystal_id"] is None
        assert res_dn.selected_reference["formula"] is None
        assert res_dn.processing_report["status_outcome"] == "success"
        assert res_dn.processing_report["status_message"] == "Generation successful."
        assert res_dn.processing_report["initial_population"]["generated_count"] >= 4
        assert res_dn.best_candidate is not None
        assert res_dn.best_candidate.is_valid is True
        assert res_dn.processing_report["relaxation_status"]["not_attempted_count"] == len(res_dn.all_unique_candidates)
        for cand in res_dn.top_candidates:
            d = cand.to_summary_dict()
            assert d["relaxation_outcome"] == "not_attempted"
            s_cif = Structure.from_str(d["cif"], fmt="cif")
            s_pos = Structure.from_str(d["poscar"], fmt="poscar")
            assert s_cif.composition.reduced_formula == d["formula"] == expected_red
            assert s_pos.composition.reduced_formula == d["formula"]
            assert len(s_cif) == len(s_pos) == d["atom_count"]
            assert len(s_cif) >= expected_atoms and len(s_cif) % expected_atoms == 0
            assert set(d["elements"]) == expected_els

    # Chemically invalid composition (He2Ne) must report actual attempt counts and fail honestly without empty-population crash
    res_bad = engine.run(
        EvolutionConfig(
            elements_query="He2Ne",
            dataset_name="auto",
            population_size=3,
            generations=1,
            adaptive_mutation=True,
            relax_candidates=False,
            max_candidates=6,
            seed=42,
        )
    )
    assert res_bad.best_candidate is None
    assert res_bad.top_candidates == []
    assert res_bad.processing_report["status_outcome"] == "generation_failed"
    assert res_bad.processing_report["status_message"] == "Generation failed."
    assert res_bad.processing_report["initial_population"]["attempted_count"] >= 3
    assert res_bad.processing_report["pymatgen_validation"]["invalid_count"] >= 1
    assert res_bad.processing_report["generated_candidates_count"] == 0

    # Partial initial population must NOT duplicate structures to meet requested population_size
    from pymatgen.core import Lattice
    s_valid1 = Structure(Lattice.cubic(5.0), ["Ca", "Cl", "Cl"], [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5]])
    s_valid2 = Structure(Lattice.tetragonal(4.8, 5.4), ["Ca", "Cl", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.2], [0.5, 0, 0.7]])
    s_bad_collide = Structure(Lattice.cubic(5.0), ["Ca", "Cl", "Cl"], [[0, 0, 0], [0.05, 0, 0], [0.5, 0.5, 0.5]])
    res_partial = engine.run(
        EvolutionConfig(
            elements_query="CaCl2",
            dataset_name="auto",
            population_size=4,
            generations=0,
            relax_candidates=False,
            seed=42,
        ),
        initial_structures=[s_valid1, s_valid2, s_bad_collide],
        references_override=[],
    )
    ip = res_partial.processing_report["initial_population"]
    assert ip["requested_population_size"] == 4
    assert ip["pymatgen_passed_count"] == 2
    assert ip["actual_population_size"] == 2
    assert ip["underfilled"] is True








