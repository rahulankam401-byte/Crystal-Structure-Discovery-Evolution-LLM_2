"""Tests for crystal structure loading, periodic validation, composition checking, and export."""

from pathlib import Path

from pymatgen.core import Lattice, Structure

from backend.crystal.structure_export import StructureExporter
from backend.crystal.structure_generator import CrystalStructureGenerator
from backend.crystal.structure_modifier import CrystalStructureModifier
from backend.crystal.validation import CrystalValidator
from backend.data.dataset_loader import DatasetLoader
from backend.data.reference_selector import ReferenceSelector


def test_validator_accepts_valid_and_rejects_periodic_collision():
    validator = CrystalValidator()

    valid = Structure(
        Lattice.cubic(4.0),
        ["Sr", "Ti", "O", "O", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    )
    res_ok = validator.validate(
        valid,
        allowed_elements=["Sr", "Ti", "O"],
        expected_formula="SrTiO3",
    )
    assert res_ok.is_valid
    assert res_ok.composition_match
    assert res_ok.element_compatible
    assert res_ok.min_distance > 1.8

    # Periodic boundary collision: atom near 0.02 and atom near 0.98 in a=4.0 A box -> d=0.16 A
    pbc_colliding = Structure(
        Lattice.cubic(4.0),
        ["Si", "Si"],
        [[0.02, 0.0, 0.0], [0.98, 0.0, 0.0]],
    )
    res_bad = validator.validate(pbc_colliding)
    assert not res_bad.is_valid
    assert res_bad.min_distance < 0.5
    assert any("collision" in r.lower() for r in res_bad.reasons)


def test_validator_composition_and_element_checks():
    validator = CrystalValidator()
    mgo = Structure(Lattice.cubic(4.2), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])

    # Wrong allowed elements
    res_elem = validator.validate(mgo, allowed_elements=["Li", "Fe", "O"])
    assert not res_elem.is_valid
    assert not res_elem.element_compatible

    # Wrong expected formula
    res_comp = validator.validate(mgo, expected_formula="MgO2", preserve_stoichiometry=True)
    assert not res_comp.is_valid
    assert not res_comp.composition_match

    # Non-stoichiometric element-system match should pass when preserve_stoichiometry=False
    res_sys = validator.validate(mgo, expected_formula="MgO2", preserve_stoichiometry=False)
    assert res_sys.is_valid

    # Load from CIF and JSON round-trip
    loaded_cif = validator.load_structure(mgo.to(fmt="cif"), fmt="cif")
    loaded_json = validator.load_structure(mgo.to(fmt="json"), fmt="json")
    assert loaded_cif.composition == loaded_json.composition


def test_generation_modification_and_export(tmp_path: Path):
    loader = DatasetLoader()
    refs = ReferenceSelector().select_references(
        loader.load_dataset("perov_5", split="train"),
        target_formula="BaTiO3",
        top_k=3,
    )
    gen = CrystalStructureGenerator(generated_dir=tmp_path / "gen", seed=7)
    candidates = gen.generate_candidates("BaTiO3", refs, num_candidates=4)
    assert len(candidates) == 4

    mod = CrystalStructureModifier(seed=7)
    strained = mod.apply_modification(
        candidates[0],
        {"operation": "lattice_strain", "parameters": {"strain_vector": [0.02, -0.01, 0.01]}},
    )
    assert len(strained) == len(candidates[0])

    exporter = StructureExporter(
        cif_dir=tmp_path / "cif",
        poscar_dir=tmp_path / "poscar",
        candidates_dir=tmp_path / "cand",
    )
    paths = exporter.export_structure(strained, candidate_id="test01")
    assert Path(paths["cif_path"]).exists()
    assert Path(paths["poscar_path"]).exists()
    assert Path(paths["json_path"]).exists()


def test_element_system_generation_and_composition_preservation(tmp_path: Path):
    gen = CrystalStructureGenerator(generated_dir=tmp_path / "gen", seed=11)
    # Elements-only query should yield multiple valid compositions strictly within {Li, Fe, O}
    cands = gen.generate_candidates(
        target_formula="",
        elements_query="Li Fe O",
        references=[],
        num_candidates=6,
    )
    assert len(cands) == 6
    for s in cands:
        elems = {el.symbol for el in s.composition.elements}
        assert elems.issubset({"Li", "Fe", "O"})

    # Modifier must block element_substitution when preserve_composition=True
    mod = CrystalStructureModifier(seed=11)
    base = cands[0]
    modified = mod.apply_modification(
        base,
        {"operation": "element_substitution", "parameters": {"from_element": "Fe", "to_element": "Co"}},
        allowed_elements=["Li", "Fe", "O"],
        preserve_composition=True,
    )
    assert modified.composition.reduced_formula == base.composition.reduced_formula


def test_llm_proposal_validation_and_fallback():
    from backend.llm.modification_proposer import ModificationProposer

    class MockBadLLMClient:
        active_provider = "mock_llm"

        def generate_json(self, prompt: str, system_instruction: str = ""):
            # Disallowed substitution when preserve_composition=True
            return {
                "operation": "element_substitution",
                "parameters": {"from_element": "Ti", "to_element": "Pb"},
                "explanation": "Bad substitution",
            }

    srtio3 = Structure(
        Lattice.cubic(3.95),
        ["Sr", "Ti", "O", "O", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    )
    proposer = ModificationProposer(llm_client=MockBadLLMClient(), seed=42)
    out_struct, prop = proposer.propose_and_apply(
        srtio3,
        target_formula="SrTiO3",
        allowed_elements=["Sr", "Ti", "O"],
        preserve_composition=True,
    )
    assert out_struct.composition.reduced_formula == "SrTiO3"
    assert prop["source"] != "mock_llm"


def test_validator_rejects_unbalanced_nonmetal_stoichiometry_and_accepts_ionic_metallic():
    validator = CrystalValidator()

    # Impossible multi-nonmetal stoichiometries with zero oxidation-state balance (e.g. He2Ne) must fail
    noble = Structure(
        Lattice.cubic(5.5),
        ["He", "He", "Ne"],
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.5]],
    )
    res_noble = validator.validate(noble, allowed_elements=["He", "Ne"], expected_formula="He2Ne")
    assert not res_noble.is_valid
    assert not res_noble.charge_balanced_heuristic
    assert any("charge-balanced" in r.lower() for r in res_noble.reasons)

    # Multi-nonmetal oxochloride SO4Cl2 supports S(+6)/O(-2)/Cl(+1) via Pymatgen all_oxi_states and valid geometry
    so4cl2 = Structure(
        Lattice.cubic(6.4),
        ["S", "O", "O", "O", "O", "Cl", "Cl"],
        [
            [0.0, 0.0, 0.0],
            [0.35, 0.0, 0.0],
            [0.0, 0.35, 0.0],
            [0.0, 0.0, 0.35],
            [0.65, 0.65, 0.0],
            [0.35, 0.35, 0.65],
            [0.65, 0.0, 0.65],
        ],
    )
    res_so4cl2 = validator.validate(so4cl2, allowed_elements=["S", "O", "Cl"], expected_formula="SO4Cl2")
    assert res_so4cl2.is_valid
    assert res_so4cl2.charge_balanced_heuristic

    # Charge-balanced ionic CaCl2 & metallic FeNiCr must pass
    cacl2 = Structure(
        Lattice.cubic(5.0),
        ["Ca", "Cl", "Cl"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5]],
    )
    res_cacl2 = validator.validate(cacl2, allowed_elements=["Ca", "Cl"], expected_formula="CaCl2")
    assert res_cacl2.is_valid
    assert res_cacl2.charge_balanced_heuristic

    fenicr = Structure(
        Lattice.cubic(4.2),
        ["Fe", "Ni", "Cr"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5]],
    )
    res_alloy = validator.validate(fenicr, allowed_elements=["Fe", "Ni", "Cr"], expected_formula="FeNiCr")
    assert res_alloy.is_valid


