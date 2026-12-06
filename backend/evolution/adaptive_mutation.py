"""Adaptive Diversity-Aware Mutation Controller (primary research contribution)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from backend.utils.helpers import clamp


@dataclass
class AdaptiveMutationState:
    """Snapshot of adaptive mutation parameters and control regime for a generation."""

    mutation_strength: float
    mutation_rate: float
    validity_rate: float
    diversity_score: float
    regime: str  # fixed | low_validity_dampen | low_diversity_boost | good_exploit_refine | steady
    delta_strength: float


class AdaptiveMutationController:
    """Adjusts crystal mutation strength dynamically from population validity and diversity.

    Mathematical Update Law (bounded, smooth, step-limited):
      Let v_t in [0, 1] be the population validity rate and d_t in [0, 1] be the structural
      diversity at generation t, and sigma_t in [sigma_min, sigma_max] be the mutation strength.

      1. Low validity (v_t < v_low):
         sigma_{t+1} = sigma_t * (1 - alpha_v * (v_low - v_t))
         (Reduces perturbation amplitude to restore geometric/chemical validity.)

      2. High validity & low diversity (v_t >= v_high and d_t < d_low):
         sigma_{t+1} = sigma_t + alpha_d * (d_low - d_t) + boost_step
         (Increases exploration amplitude to escape structural collapse / local basin.)

      3. Good validity & good diversity (v_t >= v_low and d_t >= d_good):
         sigma_{t+1} = sigma_t * (1 - decay_gamma)
         (Moderately tightens step size to refine promising crystal basins.)

      4. Intermediate regime:
         sigma_{t+1} = sigma_t

      Finally, single-step change is bounded by |sigma_{t+1} - sigma_t| <= max_step_delta,
      and clamped to [min_strength, max_strength].
    """

    def __init__(
        self,
        initial_strength: float = 1.0,
        min_strength: float = 0.25,
        max_strength: float = 2.0,
        base_rate: float = 0.45,
        min_rate: float = 0.20,
        max_rate: float = 0.85,
        low_validity_threshold: float = 0.65,
        high_validity_threshold: float = 0.85,
        low_diversity_threshold: float = 0.25,
        good_diversity_threshold: float = 0.40,
        alpha_validity: float = 0.65,
        alpha_diversity: float = 0.90,
        boost_step: float = 0.10,
        decay_gamma: float = 0.08,
        max_step_delta: float = 0.25,
        enabled: bool = True,
    ) -> None:
        self.initial_strength = clamp(float(initial_strength), min_strength, max_strength)
        self.min_strength = float(min_strength)
        self.max_strength = float(max_strength)
        self.base_rate = clamp(float(base_rate), min_rate, max_rate)
        self.min_rate = float(min_rate)
        self.max_rate = float(max_rate)

        self.low_validity_threshold = low_validity_threshold
        self.high_validity_threshold = high_validity_threshold
        self.low_diversity_threshold = low_diversity_threshold
        self.good_diversity_threshold = good_diversity_threshold
        self.alpha_validity = alpha_validity
        self.alpha_diversity = alpha_diversity
        self.boost_step = boost_step
        self.decay_gamma = decay_gamma
        self.max_step_delta = max_step_delta
        self.enabled = enabled

        self.current_strength = self.initial_strength
        self.current_rate = self.base_rate

    def update(self, validity_rate: float, diversity_score: float) -> AdaptiveMutationState:
        """Compute bounded update to mutation strength & probability from validity and diversity."""
        v = clamp(float(validity_rate), 0.0, 1.0)
        d = clamp(float(diversity_score), 0.0, 1.0)

        if not self.enabled:
            return AdaptiveMutationState(
                mutation_strength=self.initial_strength,
                mutation_rate=self.base_rate,
                validity_rate=v,
                diversity_score=d,
                regime="fixed",
                delta_strength=0.0,
            )

        prev_strength = self.current_strength

        if v < self.low_validity_threshold:
            regime = "low_validity_dampen"
            target_strength = prev_strength * (
                1.0 - self.alpha_validity * (self.low_validity_threshold - v)
            )
            target_rate = self.current_rate * 0.92
        elif v >= self.high_validity_threshold and d < self.low_diversity_threshold:
            regime = "low_diversity_boost"
            target_strength = (
                prev_strength
                + self.alpha_diversity * (self.low_diversity_threshold - d)
                + self.boost_step
            )
            target_rate = self.current_rate + 0.08
        elif v >= self.low_validity_threshold and d >= self.good_diversity_threshold:
            regime = "good_exploit_refine"
            target_strength = prev_strength * (1.0 - self.decay_gamma)
            target_rate = self.current_rate * 0.96
        else:
            regime = "steady"
            target_strength = prev_strength
            target_rate = self.current_rate

        # Bound single-step change for stability, then clamp to [min, max]
        step_delta = clamp(
            target_strength - prev_strength, -self.max_step_delta, self.max_step_delta
        )
        self.current_strength = clamp(
            prev_strength + step_delta, self.min_strength, self.max_strength
        )
        self.current_rate = clamp(target_rate, self.min_rate, self.max_rate)

        return AdaptiveMutationState(
            mutation_strength=float(self.current_strength),
            mutation_rate=float(self.current_rate),
            validity_rate=v,
            diversity_score=d,
            regime=regime,
            delta_strength=float(self.current_strength - prev_strength),
        )

    def summary(self) -> Dict[str, float]:
        return {
            "mutation_strength": round(self.current_strength, 4),
            "mutation_rate": round(self.current_rate, 4),
        }
