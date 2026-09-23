"""
environment/charging.py

Charging-station physics, factored out of ev_env.py so both the RL
environment and the non-RL baselines (baselines/rule_based.py,
baselines/nearest_charger.py) compute charging the exact same way --
otherwise a comparison between PPO/DQN and the baselines would be unfair.
"""

from dataclasses import dataclass


@dataclass
class ChargeResult:
    charge_kwh: float
    soc_before: float
    soc_after: float
    cost: float
    was_unnecessary: bool


def simulate_charge_step(
    soc: float,
    battery_capacity_kwh: float,
    max_charging_power_kw: float,
    charging_efficiency: float,
    price_per_kwh: float,
    low_soc_threshold: float,
) -> ChargeResult:
    """
    Simulates ONE charging step (matches how the RL env treats the CHARGE
    action: charge as much as possible this step, capped by charger power).
    """
    needed_kwh = (1.0 - soc) * battery_capacity_kwh
    charge_kwh = min(needed_kwh, max_charging_power_kw) * charging_efficiency
    new_soc = min(1.0, soc + charge_kwh / battery_capacity_kwh)
    cost = charge_kwh * price_per_kwh
    was_unnecessary = soc >= low_soc_threshold

    return ChargeResult(
        charge_kwh=charge_kwh,
        soc_before=soc,
        soc_after=new_soc,
        cost=cost,
        was_unnecessary=was_unnecessary,
    )


def full_charge_steps_needed(soc: float, battery_capacity_kwh: float,
                              max_charging_power_kw: float, charging_efficiency: float) -> int:
    """How many charging steps (at this station's power) to reach ~100% SOC."""
    steps = 0
    s = soc
    while s < 0.995 and steps < 20:
        needed_kwh = (1.0 - s) * battery_capacity_kwh
        charge_kwh = min(needed_kwh, max_charging_power_kw) * charging_efficiency
        s = min(1.0, s + charge_kwh / battery_capacity_kwh)
        steps += 1
    return steps