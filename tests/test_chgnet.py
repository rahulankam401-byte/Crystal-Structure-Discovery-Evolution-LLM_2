"""Tests for CHGNet compatibility, caching, relaxation comparison, and honest E_hull handling."""

import numpy as np
from pymatgen.analysis.phase_diagram import PDEntry
from pymatgen.core import Composition, Lattice, Structure

from backend.screening.chgnet_screening import CHGNetScreener
from backend.screening.relaxation import StructureRelaxer
from backend.screening.stability import StabilityAnalyzer


def test_screener_compatibility_and_caching():
    struct = Structure(
        Lattice.cubic(4.15),
        ["Mg", "O"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    screener = CHGNetScreener(backend="surrogate", use_cache=True)
    pred1 = screener.predict(struct)
    assert pred1.is_compatible
    assert not pred1.cached
    assert not pred1.is_dft
    assert pred1.backend_used == "surrogate"
    assert np.isfinite(pred1.energy_per_atom)
    assert len(pred1.forces) == len(struct)

    # Second identical call should hit cache
    pred2 = screener.predict(struct)
    assert pred2.cached
    assert screener.cache_hits == 1
    assert pred2.energy_per_atom == pred1.energy_per_atom

    # Disordered site should fail compatibility check
    disordered = Structure(Lattice.cubic(4.0), [{"Mg": 0.5, "Zn": 0.5}, "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    pred_bad = screener.predict(disordered)
    assert not pred_bad.is_compatible
    assert len(pred_bad.compatibility_reasons) > 0


def test_relaxer_comparison_and_honest_stability():
    perturbed = Structure(
        Lattice.cubic(4.25),
        ["Sr", "Ti", "O", "O", "O"],
        [
            [0.02, 0.01, 0.0],
            [0.48, 0.52, 0.5],
            [0.5, 0.5, 0.03],
            [0.5, 0.0, 0.48],
            [0.0, 0.5, 0.5],
        ],
    )
    screener = CHGNetScreener(backend="surrogate")
    relaxer = StructureRelaxer(screener=screener, max_steps=15, fmax=0.05)
    rel = relaxer.relax(perturbed)
    assert rel.final_energy_per_atom <= rel.initial_energy_per_atom + 1e-6
    assert rel.status in ("converged", "max_steps_reached")
    assert "volume_change_pct" in rel.comparison
    assert "force_reduction_pct" in rel.comparison

    # Without competing-phase PDEntries, e_above_hull MUST be unavailable (None)
    stab_unavail = StabilityAnalyzer().analyze(
        rel.relaxed_structure,
        predicted_energy_per_atom=rel.final_energy_per_atom,
    )
    assert stab_unavail.e_above_hull is None
    assert stab_unavail.e_hull_status == "unavailable"

    # With complete compatible elemental PDEntries, e_above_hull is computed
    pd_entries = [
        PDEntry(Composition("Sr"), -1.0),
        PDEntry(Composition("Ti"), -1.0),
        PDEntry(Composition("O"), -1.0),
    ]
    stab_comp = StabilityAnalyzer(competing_pd_entries=pd_entries).analyze(
        rel.relaxed_structure,
        predicted_energy_per_atom=rel.final_energy_per_atom,
    )
    assert stab_comp.e_hull_status == "computed"
    assert stab_comp.e_above_hull is not None
    assert stab_comp.e_above_hull >= 0.0


def test_pretrained_chgnet_real_dataset_screening_and_relaxation(tmp_path):
    from pathlib import Path
    from backend.data.dataset_loader import DatasetLoader
    from backend.screening.chgnet_model import CHGNetModelManager

    rt = CHGNetModelManager.inspect_runtime()
    assert rt["chgnet_installed"] is True
    assert rt["torch_installed"] is True

    entries = DatasetLoader().load_dataset("perov_5", split="train", limit=2)
    struct = entries[0].structure
    screener = CHGNetScreener(backend="chgnet", use_cache=True)
    assert screener.active_backend == "chgnet"
    assert screener.model_metadata["pretrained_only"] is True

    pred = screener.predict(struct)
    assert pred.backend_used == "chgnet"
    assert pred.is_dft is False
    assert np.isfinite(pred.energy_per_atom)
    assert len(pred.forces) == len(struct)

    # Relax and save relaxed CIF
    relaxer = StructureRelaxer(screener=screener, max_steps=10, fmax=0.05)
    rel = relaxer.relax(struct, save_dir=tmp_path / "relaxed")
    assert rel.backend_used == "chgnet"
    assert rel.final_energy_per_atom <= rel.initial_energy_per_atom + 1e-5
    assert rel.saved_cif_path is not None
    assert Path(rel.saved_cif_path).exists()


def test_auxiliary_classifier_training_and_plots(tmp_path):
    from pathlib import Path
    from backend.evaluation.model_trainer import CrystalPropertyClassifierTrainer

    trainer = CrystalPropertyClassifierTrainer(
        models_dir=tmp_path / "models",
        graphs_dir=tmp_path / "graphs",
        metrics_dir=tmp_path / "metrics",
    )
    report = trainer.train_and_evaluate(n_splits=5)
    assert report["dataset_samples"] >= 40
    assert 0.0 <= report["best_metrics"]["f1_score"] <= 1.0
    assert 0.0 <= report["best_metrics"]["roc_auc"] <= 1.0
    assert Path(report["model_path"]).exists()
    for p in report["plots"].values():
        assert Path(p).exists()

