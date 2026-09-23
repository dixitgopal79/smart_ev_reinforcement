"""
tests/test_environment.py

PHASE 1 verification script.
Run from the project root (smart-ev-rl/):

    python tests/test_environment.py

Checks:
    1. Environment imports without error
    2. reset() returns a valid observation matching observation_space
    3. action_space / observation_space are correctly shaped
    4. step() runs for a full random episode without crashing
    5. Rewards and penalties are produced and vary (not hard-coded/fake)
    6. Battery SOC actually changes as a result of actions
    7. Invalid actions are penalized
    8. Charging actually increases SOC at a charging station
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from environment.ev_env import EVRoutingEnv, CHARGE_ACTION


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def main():
    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "config.yaml"))

    section("1. IMPORT + INSTANTIATION")
    env = EVRoutingEnv(config_path=config_path, seed=42)
    print("Environment created OK.")
    print("Action space:", env.action_space)
    print("Observation space:", env.observation_space)

    section("2. RESET")
    obs, info = env.reset(seed=42)
    assert env.observation_space.contains(obs), "Observation does not match observation_space!"
    print("reset() OK. Initial obs shape:", obs.shape)
    print("Initial info:", info)
    print("Initial SOC:", env.soc)

    section("3. RANDOM EPISODE (action & reward sanity)")
    rewards = []
    socs = [env.soc]
    np.random.seed(0)

    obs, info = env.reset(seed=1)
    for i in range(30):
        action = int(np.random.randint(0, env.action_space.n))
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        socs.append(env.soc)
        print(
            f"step={info['step']:>2} action={action} node={info['current_node']:>2} "
            f"soc={info['battery_soc']:.3f} reward={reward:7.3f} "
            f"penalty={info['penalty']:7.3f} reason='{info['penalty_reason'] or info['action_reason']}'"
        )
        if terminated or truncated:
            print(">> Episode ended:", "terminated" if terminated else "truncated")
            break

    assert len(set(round(r, 3) for r in rewards)) > 1, "Rewards look hard-coded/constant!"
    assert len(set(round(s, 4) for s in socs)) > 1, "Battery SOC never changed!"
    print("\nReward variety check: PASSED (rewards differ across steps)")
    print("SOC change check: PASSED (battery SOC actually updates)")

    section("4. INVALID ACTION PENALTY CHECK")
    obs, info = env.reset(seed=2, options={"start_node": 0})
    # node 0 only has 2 neighbors -> action index 3 must be invalid
    obs, reward, terminated, truncated, info = env.step(3)
    assert info["penalty_reason"] != "", "Expected an invalid-action penalty but got none!"
    assert reward < 0, "Invalid action should produce a negative reward!"
    print(f"Invalid action correctly penalized. reward={reward:.3f}, reason='{info['penalty_reason']}'")

    section("5. CHARGING INCREASES SOC")
    obs, info = env.reset(seed=3, options={"start_node": 3, "initial_soc": 0.3})
    soc_before = env.soc
    obs, reward, terminated, truncated, info = env.step(CHARGE_ACTION)
    soc_after = env.soc
    print(f"SOC before charging: {soc_before:.3f} | SOC after charging: {soc_after:.3f}")
    assert soc_after > soc_before, "Charging did not increase SOC!"
    print("Charging SOC increase check: PASSED")

    section("ALL PHASE 1 CHECKS PASSED")


if __name__ == "__main__":
    main()