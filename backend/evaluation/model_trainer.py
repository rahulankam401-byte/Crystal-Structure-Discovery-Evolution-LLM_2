"""Train and evaluate an auxiliary crystal property classifier (Wide-Gap > 2.5 eV vs. Narrow-Gap/Metal)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymatgen.core import Element, Structure
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.config import settings
from backend.data.dataset_loader import DatasetEntry, DatasetLoader
from backend.data.preprocessing import StructurePreprocessor
from backend.utils.helpers import safe_json_dump, structure_fingerprint_id

logger = logging.getLogger(__name__)


FEATURE_NAMES = [
    "num_elements",
    "atom_count",
    "volume_per_atom",
    "density",
    "a",
    "b",
    "c",
    "alpha",
    "beta",
    "gamma",
    "spacegroup_number",
    "mean_electronegativity",
    "std_electronegativity",
    "range_electronegativity",
    "mean_atomic_mass",
    "mean_atomic_radius",
    "min_periodic_distance",
]


def extract_ml_features(structure: Structure, preprocessor: Optional[StructurePreprocessor] = None) -> List[float]:
    """Extract purely structural & compositional descriptors (zero target leakage)."""
    prep = preprocessor or StructurePreprocessor()
    base = prep.extract_features(structure)

    electronegs = [
        float(el.X)
        for el in structure.composition.elements
        if el.X is not None and not np.isnan(el.X)
    ]
    en_range = float(max(electronegs) - min(electronegs)) if len(electronegs) >= 2 else 0.0
    radii = [float(Element(site.specie.symbol).atomic_radius or 1.35) for site in structure]

    n = len(structure)
    if n > 1:
        dist_mat = structure.distance_matrix
        mask = ~np.eye(n, dtype=bool)
        min_dist = min(float(np.min(dist_mat[mask])), float(min(structure.lattice.abc)))
    else:
        min_dist = float(min(structure.lattice.abc))

    return [
        float(base["num_elements"]),
        float(base["atom_count"]),
        float(base["volume_per_atom"]),
        float(base["density"]),
        float(base["a"]),
        float(base["b"]),
        float(base["c"]),
        float(base["alpha"]),
        float(base["beta"]),
        float(base["gamma"]),
        float(base["spacegroup_number"]),
        float(base["mean_electronegativity"] or 1.8),
        float(base["std_electronegativity"] or 0.0),
        en_range,
        float(base["mean_atomic_mass"] or 28.0),
        float(np.mean(radii)),
        min_dist,
    ]


class CrystalPropertyClassifierTrainer:
    """Trains and cross-validates crystal property classifiers and plots Confusion Matrix, F1, and ROC."""

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        graphs_dir: Optional[Path] = None,
        metrics_dir: Optional[Path] = None,
        bandgap_threshold: float = 2.5,
        seed: int = 42,
    ) -> None:
        self.models_dir = Path(models_dir or settings.auxiliary_models_dir)
        self.graphs_dir = Path(graphs_dir or settings.graphs_dir)
        self.metrics_dir = Path(metrics_dir or settings.metrics_dir)
        for d in (self.models_dir, self.graphs_dir, self.metrics_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.bandgap_threshold = bandgap_threshold
        self.seed = seed

    def load_deduplicated_dataset(self) -> Tuple[np.ndarray, np.ndarray, List[DatasetEntry]]:
        """Load unique crystal structures with valid band_gap labels across mp20, perov_5, and carbon_24."""
        loader = DatasetLoader()
        prep = StructurePreprocessor()
        seen: Dict[str, DatasetEntry] = {}

        for ds in ("mp20", "perov_5", "carbon_24"):
            for sp in ("train", "val", "test"):
                try:
                    entries = loader.load_dataset(ds, split=sp)
                except Exception:
                    continue
                for entry in entries:
                    if entry.band_gap is None:
                        continue
                    fp = structure_fingerprint_id(entry.structure)
                    if fp not in seen:
                        seen[fp] = entry

        unique_entries = list(seen.values())
        X = np.array([extract_ml_features(e.structure, prep) for e in unique_entries], dtype=float)
        y = np.array([1 if e.band_gap > self.bandgap_threshold else 0 for e in unique_entries], dtype=int)
        return X, y, unique_entries

    def train_and_evaluate(self, n_splits: int = 5) -> Dict[str, Any]:
        """Run Stratified K-Fold CV across 3 model families, save best model, metrics, and plots."""
        X, y, entries = self.load_deduplicated_dataset()
        if len(y) < 10:
            raise ValueError("Insufficient labeled structures for model training.")

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)

        models = {
            "RandomForest": RandomForestClassifier(
                n_estimators=150, max_depth=6, random_state=self.seed
            ),
            "GradientBoosting": GradientBoostingClassifier(
                n_estimators=100, learning_rate=0.08, max_depth=3, random_state=self.seed
            ),
            "LogisticRegression": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, random_state=self.seed)),
                ]
            ),
        }

        results_by_model: Dict[str, Dict[str, Any]] = {}
        roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
        best_name = ""
        best_f1 = -1.0

        for name, model in models.items():
            oof_probs = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
            oof_preds = (oof_probs >= 0.5).astype(int)

            cm = confusion_matrix(y, oof_preds, labels=[0, 1])
            fpr, tpr, _ = roc_curve(y, oof_probs)
            roc_auc = float(auc(fpr, tpr))
            acc = float(accuracy_score(y, oof_preds))
            prec = float(precision_score(y, oof_preds, zero_division=0))
            rec = float(recall_score(y, oof_preds, zero_division=0))
            f1 = float(f1_score(y, oof_preds, zero_division=0))
            f1_macro = float(f1_score(y, oof_preds, average="macro", zero_division=0))

            roc_curves[name] = (fpr, tpr, roc_auc)
            results_by_model[name] = {
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "f1_macro": round(f1_macro, 4),
                "roc_auc": round(roc_auc, 4),
                "confusion_matrix": cm.tolist(),
                "oof_probs": oof_probs.tolist(),
                "oof_preds": oof_preds.tolist(),
            }

            if f1 > best_f1 or (abs(f1 - best_f1) < 1e-6 and roc_auc > results_by_model.get(best_name, {}).get("roc_auc", 0.0)):
                best_f1 = f1
                best_name = name

        # Refit best model on full deduplicated dataset and persist artifact
        best_model = models[best_name]
        best_model.fit(X, y)
        model_path = self.models_dir / "bandgap_classifier.joblib"
        joblib.dump(
            {
                "model": best_model,
                "model_name": best_name,
                "feature_names": FEATURE_NAMES,
                "bandgap_threshold_ev": self.bandgap_threshold,
            },
            model_path,
        )

        best_res = results_by_model[best_name]
        best_cm = np.array(best_res["confusion_matrix"])
        best_probs = np.array(best_res["oof_probs"])

        # Generate individual and combined plots
        cm_path = self._plot_confusion_matrix(best_cm, best_name)
        f1_path = self._plot_f1_metrics(y, best_probs, best_res, best_name)
        roc_path = self._plot_roc_curves(roc_curves)
        combined_path = self._plot_combined_summary(best_cm, y, best_probs, best_res, roc_curves, best_name)

        report = {
            "task": f"Crystal Band-Gap Classification (band_gap > {self.bandgap_threshold} eV)",
            "evaluation_protocol": f"Stratified {n_splits}-Fold Cross-Validation (out-of-fold predictions)",
            "dataset_samples": int(len(y)),
            "class_counts": {
                f"Narrow/Metal (<= {self.bandgap_threshold} eV)": int(np.sum(y == 0)),
                f"Wide-Gap (> {self.bandgap_threshold} eV)": int(np.sum(y == 1)),
            },
            "best_model": best_name,
            "model_path": str(model_path),
            "best_metrics": {
                k: v
                for k, v in best_res.items()
                if k not in ("oof_probs", "oof_preds")
            },
            "all_models": {
                m_name: {k: v for k, v in m_res.items() if k not in ("oof_probs", "oof_preds")}
                for m_name, m_res in results_by_model.items()
            },
            "plots": {
                "confusion_matrix": str(cm_path),
                "f1_score": str(f1_path),
                "roc_curve": str(roc_path),
                "combined_summary": str(combined_path),
            },
        }
        report_path = self.metrics_dir / "classifier_evaluation.json"
        safe_json_dump(report, report_path)
        report["report_path"] = str(report_path)
        return report

    def _plot_confusion_matrix(self, cm: np.ndarray, model_name: str) -> Path:
        fig, ax = plt.subplots(figsize=(5.5, 4.6))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        labels = [f"<= {self.bandgap_threshold} eV", f"> {self.bandgap_threshold} eV"]
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=labels,
            yticklabels=labels,
            xlabel="Predicted Class",
            ylabel="True Class",
            title=f"Confusion Matrix ({model_name}, 5-Fold OOF)",
        )
        total = max(1, int(np.sum(cm)))
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                val = int(cm[i, j])
                pct = 100.0 * val / total
                ax.text(
                    j,
                    i,
                    f"{val}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color="white" if val > thresh else "#0f172a",
                )
        fig.tight_layout()
        out = self.graphs_dir / "confusion_matrix.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out

    def _plot_f1_metrics(
        self,
        y_true: np.ndarray,
        probs: np.ndarray,
        metrics: Dict[str, Any],
        model_name: str,
    ) -> Path:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

        # Left: Metric bar summary
        names = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
        vals = [
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1_score"],
            metrics["roc_auc"],
        ]
        colors = ["#64748b", "#0284c7", "#0ea5e9", "#22c55e", "#8b5cf6"]
        bars = ax1.bar(names, vals, color=colors)
        ax1.set_ylim(0, 1.12)
        ax1.set_ylabel("Score")
        ax1.set_title(f"Classification Metrics ({model_name})")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        for bar, val in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.025,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

        # Right: F1-score vs. probability threshold
        thresholds = np.linspace(0.1, 0.9, 41)
        f1s = [f1_score(y_true, (probs >= t).astype(int), zero_division=0) for t in thresholds]
        ax2.plot(thresholds, f1s, color="#22c55e", linewidth=2.3, label="F1-Score")
        best_idx = int(np.argmax(f1s))
        ax2.scatter([thresholds[best_idx]], [f1s[best_idx]], color="#ef4444", zorder=5,
                    label=f"Max F1={f1s[best_idx]:.3f} @ t={thresholds[best_idx]:.2f}")
        ax2.axvline(0.5, color="#64748b", linestyle="--", linewidth=1.2, label="Default t=0.50")
        ax2.set_xlim(0.08, 0.92)
        ax2.set_ylim(0, 1.08)
        ax2.set_xlabel("Decision Threshold")
        ax2.set_ylabel("F1-Score")
        ax2.set_title("F1-Score vs. Threshold")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(fontsize=8)

        fig.tight_layout()
        out = self.graphs_dir / "f1_score_metrics.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out

    def _plot_roc_curves(
        self, roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]]
    ) -> Path:
        fig, ax = plt.subplots(figsize=(6.0, 4.8))
        palette = {
            "RandomForest": "#2563eb",
            "GradientBoosting": "#16a34a",
            "LogisticRegression": "#f59e0b",
        }
        for name, (fpr, tpr, roc_auc) in roc_curves.items():
            ax.plot(
                fpr,
                tpr,
                linewidth=2.2,
                color=palette.get(name, "#0284c7"),
                label=f"{name} (AUC = {roc_auc:.3f})",
            )
        ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.3, label="Random Baseline (AUC = 0.500)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.04)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve — Crystal Band-Gap Classification")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=9)
        fig.tight_layout()
        out = self.graphs_dir / "roc_curve.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out

    def _plot_combined_summary(
        self,
        cm: np.ndarray,
        y_true: np.ndarray,
        probs: np.ndarray,
        metrics: Dict[str, Any],
        roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
        model_name: str,
    ) -> Path:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

        # Panel 1: Confusion Matrix
        ax_cm = axes[0]
        im = ax_cm.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
        labels = [f"<= {self.bandgap_threshold} eV", f"> {self.bandgap_threshold} eV"]
        ax_cm.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=labels,
            yticklabels=labels,
            xlabel="Predicted",
            ylabel="True",
            title=f"Confusion Matrix ({model_name})",
        )
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                val = int(cm[i, j])
                ax_cm.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold",
                    color="white" if val > thresh else "#0f172a",
                )

        # Panel 2: F1-Score & Metrics
        ax_f1 = axes[1]
        m_names = ["Acc", "Prec", "Recall", "F1", "AUC"]
        m_vals = [
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1_score"],
            metrics["roc_auc"],
        ]
        bars = ax_f1.bar(m_names, m_vals, color=["#64748b", "#0284c7", "#0ea5e9", "#22c55e", "#8b5cf6"])
        ax_f1.set_ylim(0, 1.12)
        ax_f1.set_ylabel("Score")
        ax_f1.set_title(f"F1 & Metrics ({model_name})")
        ax_f1.grid(axis="y", linestyle="--", alpha=0.35)
        for bar, val in zip(bars, m_vals):
            ax_f1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.025,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

        # Panel 3: ROC Curve
        ax_roc = axes[2]
        palette = {
            "RandomForest": "#2563eb",
            "GradientBoosting": "#16a34a",
            "LogisticRegression": "#f59e0b",
        }
        for name, (fpr, tpr, roc_auc) in roc_curves.items():
            ax_roc.plot(
                fpr,
                tpr,
                linewidth=2.0,
                color=palette.get(name, "#0284c7"),
                label=f"{name} ({roc_auc:.3f})",
            )
        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.2)
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title("ROC Curves (5-Fold OOF)")
        ax_roc.grid(True, linestyle="--", alpha=0.35)
        ax_roc.legend(loc="lower right", fontsize=8)

        fig.tight_layout()
        out = self.graphs_dir / "model_evaluation_combined.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out


if __name__ == "__main__":
    import json

    trainer = CrystalPropertyClassifierTrainer()
    report = trainer.train_and_evaluate()
    print(json.dumps(report, indent=2))
