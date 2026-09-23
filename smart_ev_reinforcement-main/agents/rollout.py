"""
agents/rollout.py

Single entry point the Streamlit dashboard (and anything else) calls to get
one concrete route + per-node telemetry for ANY algorithm -- PPO, DQN, or
one of the three non-RL baselines -- so the animation, metrics cards, and
comparison table are all driven from the exact same data shape regardless
of which policy produced it.
"""

import os
from dataclasses import dataclass, field

from agents.model_utils import make_env, load_config, MODELS_DIR
from environment.road_network import build_road_network, node_name
from baselines.shortest_path import run_shortest_path_episode
from baselines.nearest_charger import run_nearest_charger_episode
from baselines.rule_based import run_rule_based_episode


@dataclass
class Trajectory:
    algorithm: str
    success: bool
    route: list
    route_names: list
    soc_at_node: list
    charging_nodes: set
    total_distance: float
    total_time: float
    energy_consumed: float
    charging_cost: float
    total_reward: float = 0.0
    total_penalty: float = 0.0
    step_log: list = field(default_factory=list)
    failure_reason: str = ""


def _rl_trajectory(algorithm: str, start_node: int, destination_node: int, initial_soc: float) -> Trajectory:
    from stable_baselines3 import PPO, DQN

    model_path = os.path.join(MODELS_DIR, f"{algorithm.lower()}_ev_model.zip")
    if not os.path.exists(model_path):
        return Trajectory(
            algorithm=algorithm, success=False, route=[start_node],
            route_names=[node_name(start_node)], soc_at_node=[initial_soc],
            charging_nodes=set(), total_distance=0, total_time=0,
            energy_consumed=0, charging_cost=0,
            failure_reason=f"No trained model at {model_path}. Run agents/train_{algorithm.lower()}.py first.",
        )

    cls = PPO if algorithm == "PPO" else DQN
    model = cls.load(model_path)
    env = make_env()

    obs, info = env.reset(options={
        "start_node": start_node, "destination_node": destination_node, "initial_soc": initial_soc,
    })
    done = False
    total_reward = total_penalty = 0.0
    soc_at_node = [initial_soc]
    charging_nodes = set()
    step_log = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        prev_node = env.current_node
        obs, reward, terminated, truncated, info = env.step(int(action))
        total_reward += reward
        total_penalty += info["penalty"]
        step_log.append(info)
        if env.current_node != prev_node:
            soc_at_node.append(env.soc)
        elif info["action_reason"].startswith("Charged"):
            charging_nodes.add(env.current_node)
            soc_at_node[-1] = env.soc
        done = terminated or truncated

    total_distance = sum(
        env.graph.edges[a, b]["distance_km"] for a, b in zip(env.route_taken[:-1], env.route_taken[1:])
    )
    total_time = sum(
        env.graph.edges[a, b]["travel_time_min"] for a, b in zip(env.route_taken[:-1], env.route_taken[1:])
    )
    total_energy = sum(
        env.graph.edges[a, b]["energy_consumption"] for a, b in zip(env.route_taken[:-1], env.route_taken[1:])
    )
    total_cost = sum(c["cost"] for c in env.charging_events)

    return Trajectory(
        algorithm=algorithm,
        success=(env.current_node == destination_node),
        route=env.route_taken,
        route_names=[node_name(n) for n in env.route_taken],
        soc_at_node=(soc_at_node + [soc_at_node[-1]] * (len(env.route_taken) - len(soc_at_node)))[:len(env.route_taken)],
        charging_nodes=charging_nodes,
        total_distance=round(total_distance, 2),
        total_time=round(total_time, 2),
        energy_consumed=round(total_energy, 3),
        charging_cost=round(total_cost, 2),
        total_reward=round(total_reward, 2),
        total_penalty=round(total_penalty, 2),
        step_log=step_log,
    )


def _baseline_trajectory(algorithm: str, start_node: int, destination_node: int, initial_soc: float) -> Trajectory:
    cfg = load_config()
    graph = build_road_network(seed=cfg["network"]["seed"])
    fn_map = {
        "ShortestPath": run_shortest_path_episode,
        "NearestCharger": run_nearest_charger_episode,
        "RuleBased": run_rule_based_episode,
    }
    result = fn_map[algorithm](graph, cfg, start_node, destination_node, initial_soc)

    route = result["route"]
    soc_at_node = [initial_soc]
    battery_capacity = cfg["environment"]["battery_capacity_kwh"]
    running_soc = initial_soc
    for a, b in zip(route[:-1], route[1:]):
        edge = graph.edges[a, b]
        running_soc = max(0.0, running_soc - edge["energy_consumption"] / battery_capacity)
        soc_at_node.append(running_soc)

    return Trajectory(
        algorithm=result["algorithm"],
        success=result["success"],
        route=route,
        route_names=result["route_names"],
        soc_at_node=soc_at_node,
        charging_nodes=set(),
        total_distance=result["total_distance"],
        total_time=result["total_time"],
        energy_consumed=result["energy_consumed"],
        charging_cost=result["charging_cost"],
        failure_reason=result.get("failure_reason", ""),
    )


def get_trajectory(algorithm: str, start_node: int, destination_node: int, initial_soc: float) -> Trajectory:
    """Main entry point: dispatches to RL rollout or baseline rollout by algorithm name."""
    if algorithm in ("PPO", "DQN"):
        return _rl_trajectory(algorithm, start_node, destination_node, initial_soc)
    return _baseline_trajectory(algorithm, start_node, destination_node, initial_soc)