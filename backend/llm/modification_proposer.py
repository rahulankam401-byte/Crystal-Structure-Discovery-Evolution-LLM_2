"""Proposes crystal structures/modifications from LLM or rule-based operators, strictly validated by Pymatgen."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pymatgen.core import Composition, Structure

from backend.config import settings
from backend.crystal.structure_modifier import CrystalStructureModifier
from backend.crystal.validation import CrystalValidator, ValidationResult
from backend.llm.llm_client import LLMClient
from backend.llm.prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)


class ModificationProposer:
    """Parses MatLLMSearch-style JSON crystal proposals and independently validates via Pymatgen."""

    VALID_OPERATIONS = (
        "lattice_strain",
        "symmetry_preserving_strain",
        "atomic_displacement",
        "volume_scale",
        "shear_deformation",
        "site_swap",
        "parent_crossover",
        "element_substitution",
    )

    REQUIRED_MATLLM_KEYS = ("formula", "operation", "parent_references", "explanation")

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        prompt_builder: Optional[PromptBuilder] = None,
        modifier: Optional[CrystalStructureModifier] = None,
        validator: Optional[CrystalValidator] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.llm_client = llm_client or LLMClient()
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.modifier = modifier or CrystalStructureModifier(seed=seed)
        self.validator = validator or CrystalValidator()
        self.rng = np.random.default_rng(seed if seed is not None else settings.random_seed)
        self.total_proposals: int = 0
        self.llm_attempts: int = 0
        self.llm_accepted: int = 0
        self.llm_rejected: int = 0
        self.rule_fallback_count: int = 0

    def telemetry(self) -> Dict[str, Any]:
        """Return observed crystallographic operator proposal and Pymatgen acceptance counts."""
        rate = (
            round(self.llm_accepted / self.llm_attempts, 4)
            if self.llm_attempts > 0
            else None
        )
        return {
            "total_proposals": self.total_proposals,
            "proposal_count": self.llm_attempts,
            "successful_proposals": self.llm_accepted,
            "rejected_proposals": self.llm_rejected,
            "successful_proposal_rate": rate,
            "rule_fallback_count": self.rule_fallback_count,
        }

    def propose_from_parents(
        self,
        parents: Sequence[Tuple[str, Structure, Optional[Dict[str, Any]]]],
        target_formula: str,
        allowed_elements: Optional[Sequence[str]] = None,
        preserve_composition: bool = True,
        generation: int = 0,
        diversity_score: float = 0.5,
        validity_rate: float = 1.0,
        mutation_strength: float = 1.0,
        use_rule_fallback: bool = True,
    ) -> Dict[str, Any]:
        """Generate a crystallographic structure modification from parent structures and validate via Pymatgen."""
        if not parents:
            raise ValueError("At least one parent structure is required.")

        self.total_proposals += 1
        primary_id, primary_struct, _ = parents[0]
        if preserve_composition:
            expected_formula = target_formula.strip() or primary_struct.composition.reduced_formula
        else:
            expected_formula = None

        self.llm_attempts += 1
        rule_prop = self._rule_based_proposal(
            structure=primary_struct,
            diversity_score=diversity_score,
            mutation_strength=mutation_strength,
        )
        mod_struct = self.modifier.apply_modification(
            structure=primary_struct,
            proposal=rule_prop,
            allowed_elements=allowed_elements,
            preserve_composition=preserve_composition,
        )
        val = self.validator.validate(
            mod_struct,
            allowed_elements=allowed_elements,
            expected_formula=expected_formula,
            preserve_stoichiometry=preserve_composition,
        )
        if not val.is_valid:
            mod_struct = self.modifier.displace_atoms(primary_struct, sigma=0.015)
            val = self.validator.validate(
                mod_struct,
                allowed_elements=allowed_elements,
                expected_formula=expected_formula,
                preserve_stoichiometry=preserve_composition,
            )

        if val.is_valid:
            self.llm_accepted += 1
        else:
            self.llm_rejected += 1

        return {
            "accepted": val.is_valid,
            "source": "crystallographic_operator",
            "model_name": "crystallographic_operators_v1",
            "formula": mod_struct.composition.reduced_formula,
            "structure": mod_struct,
            "poscar": str(mod_struct.to(fmt="poscar")),
            "operation": rule_prop["operation"],
            "parent_references": [primary_id],
            "explanation": rule_prop["explanation"],
            "rationale": rule_prop["explanation"],
            "validation": val.to_dict(),
            "parameters": rule_prop.get("parameters", {}),
        }

    def validate_matllm_response(
        self,
        raw: Dict[str, Any],
        allowed_elements: Optional[Sequence[str]] = None,
        expected_formula: Optional[str] = None,
        preserve_stoichiometry: bool = True,
    ) -> Tuple[Optional[Structure], Optional[ValidationResult], str]:
        """Strictly parse and independently validate a MatLLMSearch JSON proposal."""
        for key in self.REQUIRED_MATLLM_KEYS:
            if key not in raw or raw[key] in (None, ""):
                return None, None, f"Missing required JSON field '{key}'."

        if not isinstance(raw["parent_references"], list):
            return None, None, "'parent_references' must be a JSON list."

        op = str(raw["operation"]).strip()
        if op not in self.VALID_OPERATIONS:
            return None, None, f"Unsupported operation '{op}'."

        if preserve_stoichiometry and op == "element_substitution":
            return None, None, "Operation 'element_substitution' disallowed when preserve_composition=True."

        raw_struct_text = raw.get("poscar") or raw.get("cif") or raw.get("structure")
        if not isinstance(raw_struct_text, str) or not raw_struct_text.strip():
            return None, None, "Missing structure representation ('poscar' or 'cif')."

        try:
            fmt = "cif" if ("cif" in raw and not raw.get("poscar")) else "poscar"
            struct = self.validator.load_structure(raw_struct_text, fmt=fmt)
        except Exception as exc:
            return None, None, f"Failed to parse structure string: {exc}"

        # Verify claimed formula matches the parsed POSCAR/CIF (never trust LLM text!)
        try:
            claimed_comp = Composition(str(raw["formula"]))
            actual_comp = struct.composition
            matches = (
                claimed_comp.reduced_formula == actual_comp.reduced_formula
                or claimed_comp.fractional_composition.almost_equals(
                    actual_comp.fractional_composition,
                    rtol=1e-2,
                    atol=1e-2,
                )
            )
            if not matches:
                return (
                    None,
                    None,
                    f"Formula inconsistency: LLM claimed '{claimed_comp.reduced_formula}' but parsed structure is '{actual_comp.reduced_formula}'.",
                )
        except Exception as exc:
            return None, None, f"Invalid claimed formula '{raw['formula']}': {exc}"

        val = self.validator.validate(
            struct,
            allowed_elements=allowed_elements,
            expected_formula=expected_formula,
            preserve_stoichiometry=preserve_stoichiometry,
        )
        if not val.is_valid:
            return None, val, f"Pymatgen validation rejected structure: {'; '.join(val.reasons)}"

        return struct, val, ""

    def propose_and_apply(
        self,
        structure: Structure,
        target_formula: str,
        fitness_info: Optional[Dict[str, Any]] = None,
        generation: int = 0,
        diversity_score: float = 0.5,
        validity_rate: float = 1.0,
        mutation_strength: float = 1.0,
        allowed_elements: Optional[Sequence[str]] = None,
        preserve_composition: bool = True,
    ) -> Tuple[Structure, Dict[str, Any]]:
        """Backward-compatible single-parent proposal + modification + validation."""
        res = self.propose_from_parents(
            parents=[("parent_0", structure, fitness_info)],
            target_formula=target_formula,
            allowed_elements=allowed_elements,
            preserve_composition=preserve_composition,
            generation=generation,
            diversity_score=diversity_score,
            validity_rate=validity_rate,
            mutation_strength=mutation_strength,
            use_rule_fallback=True,
        )
        return res["structure"], res

    def _rule_based_proposal(
        self,
        structure: Structure,
        diversity_score: float,
        mutation_strength: float,
    ) -> Dict[str, Any]:
        vol_per_atom = structure.volume / max(1, len(structure))
        scale_amp = float(np.clip(mutation_strength, 0.2, 2.5))

        if vol_per_atom > 32.0:
            msg = f"High volume/atom ({vol_per_atom:.1f} A^3); compress cell toward equilibrium packing."
            return {
                "operation": "volume_scale",
                "parameters": {"factor": float(np.clip(0.95 - 0.02 * scale_amp, 0.85, 0.98))},
                "rationale": msg,
                "explanation": msg,
                "source": "rule_based",
            }
        if vol_per_atom < 10.5:
            msg = f"Compact volume/atom ({vol_per_atom:.1f} A^3); expand lattice to relieve repulsion."
            return {
                "operation": "volume_scale",
                "parameters": {"factor": float(np.clip(1.04 + 0.02 * scale_amp, 1.01, 1.15))},
                "rationale": msg,
                "explanation": msg,
                "source": "rule_based",
            }

        if diversity_score < 0.35:
            if len(structure.composition.elements) >= 2 and self.rng.random() < 0.45:
                msg = "Low diversity; swap distinct atomic sites while preserving composition."
                return {
                    "operation": "site_swap",
                    "parameters": {},
                    "rationale": msg,
                    "explanation": msg,
                    "source": "rule_based",
                }
            msg = "Low diversity; apply bounded lattice shear to explore new basin."
            return {
                "operation": "shear_deformation",
                "parameters": {"shear": float(self.rng.choice([-1, 1]) * 0.025 * scale_amp)},
                "rationale": msg,
                "explanation": msg,
                "source": "rule_based",
            }

        roll = self.rng.random()
        if roll < 0.35:
            msg = "Apply symmetry-preserving lattice scaling."
            return {
                "operation": "symmetry_preserving_strain",
                "parameters": {"amplitude": float(0.02 * scale_amp)},
                "rationale": msg,
                "explanation": msg,
                "source": "rule_based",
            }
        if roll < 0.70:
            strain = self.rng.normal(0.0, 0.025 * scale_amp, size=3).tolist()
            msg = "Explore anisotropic lattice relaxation around candidate basin."
            return {
                "operation": "lattice_strain",
                "parameters": {"strain_vector": strain},
                "rationale": msg,
                "explanation": msg,
                "source": "rule_based",
            }

        msg = "Fine-tune internal fractional coordinates."
        return {
            "operation": "atomic_displacement",
            "parameters": {"sigma": float(0.02 * scale_amp)},
            "rationale": msg,
            "explanation": msg,
            "source": "rule_based",
        }
