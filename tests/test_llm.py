"""Tests for offline crystallographic modification operators and strict Pymatgen structure validation (no external LLM/Gemini)."""

import json

from pymatgen.core import Lattice, Structure

from backend.data.dataset_loader import DatasetLoader
from backend.llm.llm_client import LLMClient
from backend.llm.llm_config import LLMConfig
from backend.llm.modification_proposer import ModificationProposer


def test_offline_crystallographic_config_without_gemini():
    cfg = LLMConfig()
    info = cfg.describe_hardware_and_model()
    assert info["gemini_removed"] is True
    assert info["mode"] == "offline_crystallographic_operators"
    client = LLMClient()
    assert client.active_provider == "crystallographic_operators"
    assert client.generate_json("ignored")["_fallback"] is True


def test_crystallographic_operator_proposals_are_valid():
    entries = DatasetLoader().load_dataset("perov_5", split="train", limit=2)
    ref_entry = entries[0]
    proposer = ModificationProposer(seed=42)
    res = proposer.propose_from_parents(
        parents=[(ref_entry.material_id, ref_entry.structure, None)],
        target_formula=ref_entry.formula,
        allowed_elements=[el.symbol for el in ref_entry.structure.composition.elements],
        preserve_composition=True,
        diversity_score=0.2,
        mutation_strength=1.0,
    )
    assert res["accepted"] is True
    assert res["source"] == "crystallographic_operator"
    assert res["formula"] == ref_entry.formula
    tel = proposer.telemetry()
    assert tel["proposal_count"] == 1
    assert tel["successful_proposals"] == 1


def test_structural_json_validator_rejects_colliding_atoms():
    entries = DatasetLoader().load_dataset("perov_5", split="train", limit=1)
    ref_entry = entries[0]
    proposer = ModificationProposer(seed=42)

    strained = Structure(
        Lattice(ref_entry.structure.lattice.matrix * 1.01),
        ref_entry.structure.species,
        ref_entry.structure.frac_coords,
    )
    valid_raw = json.loads(
        json.dumps(
            {
                "formula": strained.composition.reduced_formula,
                "poscar": str(strained.to(fmt="poscar")),
                "operation": "volume_scale",
                "parent_references": [ref_entry.material_id],
                "explanation": "Mild 1% isotropic lattice expansion.",
            }
        )
    )
    s_ok, v_ok, reason_ok = proposer.validate_matllm_response(
        raw=valid_raw,
        allowed_elements=[el.symbol for el in ref_entry.structure.composition.elements],
        expected_formula=ref_entry.formula,
        preserve_stoichiometry=True,
    )
    assert s_ok is not None and v_ok is not None and v_ok.is_valid
    assert reason_ok == ""

    colliding = Structure(
        Lattice.cubic(4.0),
        ["Ba", "Ti", "O", "O", "O"],
        [[0, 0, 0], [0.02, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    )
    bad_raw = {
        "formula": colliding.composition.reduced_formula,
        "poscar": str(colliding.to(fmt="poscar")),
        "operation": "atomic_displacement",
        "parent_references": [ref_entry.material_id],
        "explanation": "Colliding atoms should fail validation",
    }
    s_bad, v_bad, reason_bad = proposer.validate_matllm_response(
        raw=bad_raw,
        allowed_elements=[el.symbol for el in ref_entry.structure.composition.elements],
        expected_formula=ref_entry.formula,
        preserve_stoichiometry=True,
    )
    assert s_bad is None
    assert "collision" in reason_bad.lower()
