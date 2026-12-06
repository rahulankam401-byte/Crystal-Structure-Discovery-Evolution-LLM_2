"""Mutation operator combining LLM/rule-based proposals with composition-aware modifiers."""

from __future__ import annotations

from typing import Optional, Sequence

from backend.crystal.structure_modifier import CrystalStructureModifier
from backend.evolution.population import CandidateIndividual
from backend.llm.modification_proposer import ModificationProposer


class CrystalMutator:
    """Produces mutated crystal offspring via ModificationProposer + CrystalStructureModifier."""

    def __init__(
        self,
        modifier: Optional[CrystalStructureModifier] = None,
        proposer: Optional[ModificationProposer] = None,
    ) -> None:
        self.modifier = modifier or CrystalStructureModifier()
        self.proposer = proposer or ModificationProposer(modifier=self.modifier)

    def mutate(
        self,
        parent: CandidateIndividual,
        target_formula: str,
        generation: int,
        diversity_score: float = 0.5,
        validity_rate: float = 1.0,
        mutation_strength: float = 1.0,
        allowed_elements: Optional[Sequence[str]] = None,
        preserve_composition: bool = True,
    ) -> CandidateIndividual:
        """Propose, apply, and validate a physical crystal modification to a parent candidate."""
        new_struct, proposal = self.proposer.propose_and_apply(
            structure=parent.structure,
            target_formula=target_formula,
            fitness_info={
                "energy_per_atom": parent.energy_per_atom,
                "fitness": parent.fitness,
            },
            generation=generation,
            diversity_score=diversity_score,
            validity_rate=validity_rate,
            mutation_strength=mutation_strength,
            allowed_elements=allowed_elements,
            preserve_composition=preserve_composition,
        )
        op_name = str(proposal.get("operation", "atomic_displacement"))
        return CandidateIndividual.from_structure(
            structure=new_struct,
            generation=generation,
            origin=f"mutation:{proposal.get('source', 'rule')}",
            operation=op_name,
            mutation_strength=mutation_strength,
            parent_ids=[parent.candidate_id],
            rationale=str(proposal.get("explanation") or proposal.get("rationale") or ""),
        )
