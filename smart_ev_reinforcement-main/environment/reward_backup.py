"""
tests/test_reward.py

Run from project root:
    python tests/test_reward.py
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from environment.reward import StepEvent, compute_reward, battery_risk_penalty

CFG = {
    "destination_reward": 100.0,
    "progress_reward": 2.0,
    "distance_penalty": 0.4,
    "time_penalty": 0.05,
    "energy_penalty": 0.6,
    "charging_cost_penalty": 0.03,
    "congestion_penalty": 1.5,
    "battery_penalty": 8.0,
    "invalid_action_penalty": 5.0,
    "repeated_node_penalty": 3.0,
    "unnecessary_charging_penalty": 2.0,
    "failure_penalty": 50.0,
}


def test_invalid_action():
    event = StepEvent(action_type="invalid")
    reward, breakdown = compute_reward(CFG, event)
    assert reward == -5.0
    assert breakdown["invalid_action_penalty"] == -5.0
    print("test_invalid_action PASSED")


def test_normal_move():
    edge = {"distance_km": 5.0, "travel_time_min": 10.0, "energy_consumption": 1.0, "congestion_factor": 0.3}
    event = StepEvent(action_type="move", edge_data=edge, progress_km=4.0)
    reward, breakdown = compute_reward(CFG, event)
    expected = 2.0 * 4.0 - 0.4 * 5.0 - 0.05 * 10.0 - 0.6 * 1.0 - 1.5 * 0.3
    assert abs(reward - expected) < 1e-6, f"{reward} != {expected}"
    print("test_normal_move PASSED")


def test_destination_reward():
    edge = {"distance_km": 2.0, "travel_time_min": 5.0, "energy_consumption": 0.5, "congestion_factor": 0.1}
    event = StepEvent(action_type="move", edge_data=edge, progress_km=2.0, reached_destination=True)
    reward, breakdown = compute_reward(CFG, event)
    assert breakdown["destination_reward"] == 100.0
    assert reward > 90
    print("test_destination_reward PASSED")


def test_battery_depleted_failure():
    edge = {"distance_km": 3.0, "travel_time_min": 6.0, "energy_consumption": 2.0, "congestion_factor": 0.2}
    event = StepEvent(action_type="move", edge_data=edge, progress_km=1.0, battery_depleted=True)
    reward, breakdown = compute_reward(CFG, event)
    assert breakdown["failure_penalty"] == -50.0
    print("test_battery_depleted_failure PASSED")


def test_unnecessary_charging_penalty():
    event = StepEvent(action_type="charge", charging_cost=50.0, was_unnecessary_charge=True)
    reward, breakdown = compute_reward(CFG, event)
    assert breakdown["unnecessary_charging_penalty"] == -2.0
    assert breakdown["charging_cost_penalty"] == -1.5
    print("test_unnecessary_charging_penalty PASSED")


def test_battery_risk_penalty_value():
    p = battery_risk_penalty(CFG, soc=0.05)
    assert p == -8.0
    print("test_battery_risk_penalty_value PASSED")


if __name__ == "__main__":
    test_invalid_action()
    test_normal_move()
    test_destination_reward()
    test_battery_depleted_failure()
    test_unnecessary_charging_penalty()
    test_battery_risk_penalty_value()
    print("\nALL REWARD TESTS PASSED")