from __future__ import annotations

from .verifier import VerifierResult

STEP_COST = -0.01          # applied on every step
INVALID_ACTION = -0.05     # malformed or unknown action
TRUNCATION_PENALTY = -0.1  # ran out of steps without submitting


def outcome_reward(result: VerifierResult) -> float:
    """Reward for a final submission: partial credit plus a bonus for full correctness."""
    reward = 0.8 * result.pass_fraction
    if result.all_passed:
        reward += 0.2
    return reward
