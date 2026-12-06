"""Builds MatLLMSearch-style crystallographic prompts with parent POSCAR structures and constraints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from pymatgen.core import Structure


class PromptBuilder:
    """Formats parent crystal POSCARs, constraints, and population diagnostics into structured JSON prompts."""

    SYSTEM_INSTRUCTION = (
        "You are an expert computational materials scientist assisting with inorganic crystal "
        "structure discovery (MatLLMSearch methodology). Given parent crystal structures in POSCAR format, "
        "propose a modified or recombined candidate crystal structure as STRICT JSON only. "
        "Required JSON keys: 'formula', 'poscar', 'operation', 'parent_references', 'explanation'. "
        "Do NOT make claims about experimental stability or DFT energies."
    )

    def build_parent_proposal_prompt(
        self,
        parents: Sequence[Tuple[str, Structure, Optional[Dict[str, Any]]]],
        target_formula: str,
        allowed_elements: Optional[Sequence[str]] = None,
        preserve_composition: bool = True,
        generation: int = 0,
        diversity_score: float = 0.5,
        validity_rate: float = 1.0,
    ) -> str:
        """Build a MatLLMSearch-style prompt showing parent POSCAR structures and strict JSON schema."""
        elems = list(allowed_elements or [])
        if not elems and parents:
            elems = sorted({el.symbol for _, s, _ in parents for el in s.composition.elements})

        parent_blocks: List[str] = []
        for idx, (ref_id, struct, meta) in enumerate(parents[:3], start=1):
            poscar_str = str(struct.to(fmt="poscar")).strip()
            e_info = ""
            if meta and meta.get("energy_per_atom") is not None:
                e_info = f" | ml_energy_per_atom={meta['energy_per_atom']:.4f} eV/atom"
            parent_blocks.append(
                f"--- Parent {idx}: id={ref_id}, formula={struct.composition.reduced_formula}, "
                f"atoms={len(struct)}{e_info} ---\n{poscar_str}"
            )

        parents_text = "\n\n".join(parent_blocks)
        allowed_ops = (
            "['lattice_strain', 'symmetry_preserving_strain', 'atomic_displacement', "
            "'volume_scale', 'shear_deformation', 'site_swap', 'parent_crossover']"
        )
        if not preserve_composition:
            allowed_ops = allowed_ops[:-1] + ", 'element_substitution']"

        return (
            f"Target system/formula: {target_formula}\n"
            f"Allowed elements: {elems}\n"
            f"Preserve exact composition: {preserve_composition}\n"
            f"Population state: generation={generation}, validity_rate={validity_rate:.2f}, diversity={diversity_score:.3f}\n"
            f"Allowed operations: {allowed_ops}\n\n"
            f"Parent Crystal Structures (POSCAR):\n{parents_text}\n\n"
            "Propose ONE new candidate structure by modifying or combining the parent structures above.\n"
            "Return STRICT JSON with exact keys:\n"
            "{\n"
            '  "formula": "<reduced chemical formula>",\n'
            '  "poscar": "<complete valid VASP POSCAR string>",\n'
            '  "operation": "<one of the allowed operations>",\n'
            '  "parent_references": ["<parent_id_1>", ...],\n'
            '  "explanation": "<concise geometric/chemical rationale>"\n'
            "}"
        )

    def build_modification_prompt(
        self,
        structure: Structure,
        target_formula: str,
        allowed_elements: Optional[Sequence[str]] = None,
        preserve_composition: bool = True,
        fitness_info: Optional[Dict[str, Any]] = None,
        generation: int = 0,
        diversity_score: float = 0.5,
        validity_rate: float = 1.0,
    ) -> str:
        """Single-parent convenience wrapper around build_parent_proposal_prompt."""
        return self.build_parent_proposal_prompt(
            parents=[("parent_0", structure, fitness_info)],
            target_formula=target_formula,
            allowed_elements=allowed_elements,
            preserve_composition=preserve_composition,
            generation=generation,
            diversity_score=diversity_score,
            validity_rate=validity_rate,
        )
