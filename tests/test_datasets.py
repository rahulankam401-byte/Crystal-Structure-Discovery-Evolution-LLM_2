"""Tests for dataset loading, schema auto-detection, duplicate detection, and summary reporting."""

from pathlib import Path

from pymatgen.core import Lattice, Structure

from backend.data.dataset_loader import DatasetLoader
from backend.data.preprocessing import StructurePreprocessor
from backend.data.reference_selector import ReferenceSelector


def test_list_and_load_all_datasets():
    loader = DatasetLoader()
    available = {d["name"] for d in loader.list_available_datasets()}
    assert {"mp20", "perov_5", "carbon_24", "matbench_mp_gap"}.issubset(available)

    for ds in ("mp20", "perov_5", "carbon_24"):
        for split in ("train", "val", "test"):
            entries, stats = loader.load_dataset_with_stats(ds, split=split)
            assert len(entries) >= 3
            assert stats["parse_success_rate"] == 1.0
            assert entries[0].structure.volume > 0

    mb_entries, mb_stats = loader.load_dataset_with_stats("matbench_mp_gap")
    assert len(mb_entries) >= 10
    assert mb_entries[0].band_gap is not None
    assert mb_stats["detected_columns"]["band_gap"] == "gap_pbe"


def test_auto_column_detection_missing_values_and_errors(tmp_path: Path):
    ds_dir = tmp_path / "mp20"
    ds_dir.mkdir(parents=True)
    valid_cif = Structure(Lattice.cubic(4.2), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]).to(fmt="cif")
    # Second row has identical structure (duplicate) and missing band_gap; third row has invalid CIF
    import pandas as pd

    df = pd.DataFrame(
        [
            {"id": "m1", "formula": "MgO", "cif_str": valid_cif, "energy_per_atom": -4.5, "band_gap": 4.8},
            {"id": "m2", "formula": "MgO", "cif_str": valid_cif, "energy_per_atom": -4.5, "band_gap": None},
            {"id": "m3", "formula": "Si", "cif_str": "INVALID_CIF_DATA", "energy_per_atom": None, "band_gap": None},
        ]
    )
    df.to_csv(ds_dir / "train.csv", index=False)

    loader = DatasetLoader(datasets_dir=tmp_path, processed_dir=tmp_path / "processed")
    entries, stats = loader.load_dataset_with_stats("mp20", split="train")
    assert len(entries) == 2
    assert stats["failed_count"] == 1
    assert stats["duplicate_structures"] == 1
    assert stats["duplicate_compositions"] == 1
    # Ensure energy_per_atom is NOT conflated with formation_energy_per_atom or e_above_hull
    assert entries[0].energy_per_atom == -4.5
    assert entries[0].formation_energy_per_atom is None
    assert entries[0].e_above_hull is None
    assert entries[1].band_gap is None


def test_dataset_summary_report_and_preprocessing(tmp_path: Path):
    loader = DatasetLoader(processed_dir=tmp_path / "processed")
    report = loader.generate_summary_report(save=True)
    assert report["total_datasets"] == 4
    assert report["total_parsed"] == report["total_records"]
    assert Path(report["report_path"]).exists()

    entries = loader.load_dataset("perov_5", split="train")
    preprocessor = StructurePreprocessor(processed_dir=tmp_path / "processed")
    processed = preprocessor.preprocess_entries(entries)
    assert len(processed) == len(entries)
    assert "provenance" in processed[0].metadata
    assert "features" in processed[0].metadata

    dup_info = preprocessor.detect_duplicates(processed)
    assert dup_info["total_entries"] == len(processed)

    filtered = preprocessor.filter_entries(processed, elements_query="Sr-Ti-O")
    assert all(set(e.elements).issubset({"Sr", "Ti", "O"}) for e in filtered)

    selector = ReferenceSelector()
    refs = selector.select_references(processed, target_formula="SrTiO3", top_k=3)
    assert len(refs) == 3
    assert refs[0].formula == "SrTiO3"
