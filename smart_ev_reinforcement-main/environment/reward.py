"""
SMART EV-RL Reward System

Reward components:
- Progress reward
- Distance penalty
- Travel time penalty
- Energy penalty
- Congestion penalty
- Destination bonus
- Battery risk penalty
- Charging cost penalty
- Unnecessary charging penalty
- Repeated node penalty
- Invalid action penalty
- Battery depletion failure penalty
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


# ============================================================
# STEP EVENT
# ============================================================

@dataclass
class StepEvent:
    """
    Describes one action taken by the EV inside the environment.
    """

    action_type: str

    edge_data: Optional[Dict[str, Any]] = None

    progress_km: float = 0.0

    reached_destination: bool = False

    battery_depleted: bool = False

    is_repeated_node: bool = False

    charging_cost: float = 0.0

    was_unnecessary_charge: bool = False

    soc_before_charge: Optional[float] = None

    soc_after: Optional[float] = None

    # Extra optional information for future extensions
    metadata: Dict[str, Any] = field(default_factory=dict)


# ============================================================
# BATTERY RISK
# ============================================================

def battery_risk_penalty(
    cfg: Dict[str, Any],
    soc: float
) -> float:
    """
    Penalize low battery state of charge.

    The configured battery penalty is applied when SOC is
    below the critical/low threshold.

    Example from project tests:
        soc = 0.05
        penalty = -8.0
    """

    battery_penalty = float(
        cfg.get("battery_penalty", 8.0)
    )

    # Very low SOC -> full configured penalty
    if soc <= 0.05:
        return -battery_penalty

    # No penalty for comfortable battery level
    if soc >= 0.20:
        return 0.0

    # Smooth penalty between 5% and 20%
    ratio = (0.20 - soc) / 0.15

    return -battery_penalty * max(
        0.0,
        min(1.0, ratio)
    )


# ============================================================
# MAIN REWARD FUNCTION
# ============================================================

def compute_reward(
    cfg: Dict[str, Any],
    event: StepEvent
):
    """
    Calculate reward for one environment step.

    Returns
    -------
    reward : float
    breakdown : dict
    """

    breakdown = {
        "progress_reward": 0.0,
        "distance_penalty": 0.0,
        "time_penalty": 0.0,
        "energy_penalty": 0.0,
        "congestion_penalty": 0.0,
        "destination_reward": 0.0,
        "charging_cost_penalty": 0.0,
        "unnecessary_charging_penalty": 0.0,
        "repeated_node_penalty": 0.0,
        "invalid_action_penalty": 0.0,
        "failure_penalty": 0.0,
        "battery_risk_penalty": 0.0,
    }

    reward = 0.0

    # ========================================================
    # INVALID ACTION
    # ========================================================

    if event.action_type == "invalid":

        penalty = float(
            cfg.get(
                "invalid_action_penalty",
                5.0
            )
        )

        breakdown["invalid_action_penalty"] = -penalty

        reward -= penalty

        return reward, breakdown

    # ========================================================
    # BATTERY DEPLETION
    # ========================================================

    if event.battery_depleted:

        penalty = float(
            cfg.get(
                "failure_penalty",
                50.0
            )
        )

        breakdown["failure_penalty"] = -penalty

        reward -= penalty

    # ========================================================
    # MOVE ACTION
    # ========================================================

    if event.action_type == "move":

        edge = event.edge_data or {}

        distance = float(
            edge.get(
                "distance_km",
                0.0
            )
        )

        travel_time = float(
            edge.get(
                "travel_time_min",
                0.0
            )
        )

        energy = float(
            edge.get(
                "energy_consumption",
                0.0
            )
        )

        congestion = float(
            edge.get(
                "congestion_factor",
                0.0
            )
        )

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        progress_weight = float(
            cfg.get(
                "progress_reward",
                2.0
            )
        )

        progress_reward = (
            progress_weight
            * float(event.progress_km)
        )

        breakdown[
            "progress_reward"
        ] = progress_reward

        reward += progress_reward

        # ----------------------------------------------------
        # Distance
        # ----------------------------------------------------

        distance_weight = float(
            cfg.get(
                "distance_penalty",
                0.4
            )
        )

        distance_penalty = (
            distance_weight
            * distance
        )

        breakdown[
            "distance_penalty"
        ] = -distance_penalty

        reward -= distance_penalty

        # ----------------------------------------------------
        # Time
        # ----------------------------------------------------

        time_weight = float(
            cfg.get(
                "time_penalty",
                0.05
            )
        )

        time_penalty = (
            time_weight
            * travel_time
        )

        breakdown[
            "time_penalty"
        ] = -time_penalty

        reward -= time_penalty

        # ----------------------------------------------------
        # Energy
        # ----------------------------------------------------

        energy_weight = float(
            cfg.get(
                "energy_penalty",
                0.6
            )
        )

        energy_penalty = (
            energy_weight
            * energy
        )

        breakdown[
            "energy_penalty"
        ] = -energy_penalty

        reward -= energy_penalty

        # ----------------------------------------------------
        # Congestion
        # ----------------------------------------------------

        congestion_weight = float(
            cfg.get(
                "congestion_penalty",
                1.5
            )
        )

        congestion_penalty = (
            congestion_weight
            * congestion
        )

        breakdown[
            "congestion_penalty"
        ] = -congestion_penalty

        reward -= congestion_penalty

        # ----------------------------------------------------
        # Repeated node
        # ----------------------------------------------------

        if event.is_repeated_node:

            repeated_penalty = float(
                cfg.get(
                    "repeated_node_penalty",
                    3.0
                )
            )

            breakdown[
                "repeated_node_penalty"
            ] = -repeated_penalty

            reward -= repeated_penalty

        # ----------------------------------------------------
        # Destination
        # ----------------------------------------------------

        if event.reached_destination:

            destination_reward = float(
                cfg.get(
                    "destination_reward",
                    100.0
                )
            )

            breakdown[
                "destination_reward"
            ] = destination_reward

            reward += destination_reward

    # ========================================================
    # CHARGE ACTION
    # ========================================================

    elif event.action_type == "charge":

        charging_cost_weight = float(
            cfg.get(
                "charging_cost_penalty",
                0.03
            )
        )

        charging_cost_penalty = (
            charging_cost_weight
            * float(event.charging_cost)
        )

        breakdown[
            "charging_cost_penalty"
        ] = -charging_cost_penalty

        reward -= charging_cost_penalty

        # ----------------------------------------------------
        # Unnecessary charging
        # ----------------------------------------------------

        if event.was_unnecessary_charge:

            unnecessary_penalty = float(
                cfg.get(
                    "unnecessary_charging_penalty",
                    2.0
                )
            )

            breakdown[
                "unnecessary_charging_penalty"
            ] = -unnecessary_penalty

            reward -= unnecessary_penalty

    # ========================================================
    # UNKNOWN ACTION TYPE
    # ========================================================

    else:

        penalty = float(
            cfg.get(
                "invalid_action_penalty",
                5.0
            )
        )

        breakdown[
            "invalid_action_penalty"
        ] = -penalty

        reward -= penalty

    # ========================================================
    # RETURN
    # ========================================================

    return reward, breakdown


# ============================================================
# DEBUG HELPER
# ============================================================

def reward_summary(
    reward: float,
    breakdown: Dict[str, float]
) -> str:
    """
    Human-readable reward breakdown.
    """

    lines = [
        f"Total Reward: {reward:.4f}"
    ]

    for key, value in breakdown.items():

        if abs(float(value)) > 1e-12:

            lines.append(
                f"{key}: {float(value):+.4f}"
            )

    return "\n".join(lines)