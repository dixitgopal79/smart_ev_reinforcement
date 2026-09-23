"""
environment/state.py

Observation-vector construction, factored out of ev_env.py.

See ev_env.py module docstring for the full field-by-field layout of the
18-dim observation. This module exists as its own file (rather than being
buried as a private method) so:
  - visualization/*.py can call describe_observation() to render a
    human-readable explanation panel in the dashboard ("why did the agent
    see the world this way at this step?")
  - unit tests can validate normalization independently of env.step()
"""

import numpy as np

MAX_NEIGHBORS = 4

OBS_FIELD_NAMES = [
    "current_node_norm",
    "destination_node_norm",
    "battery_soc",
    "remaining_energy_frac",
    "dist_to_destination_norm",
    "dist_to_nearest_charger_norm",
    "nearest_charger_available",
    "nearest_charger_price_norm",
    "neighbor0_traffic", "neighbor1_traffic", "neighbor2_traffic", "neighbor3_traffic",
    "neighbor0_energy_frac", "neighbor1_energy_frac", "neighbor2_energy_frac", "neighbor3_energy_frac",
    "battery_risk_flag",
    "steps_remaining_frac",
]


def build_observation(env) -> np.ndarray:
    """
    Builds the normalized observation vector for the given EVRoutingEnv
    instance `env` (uses env.graph, env.current_node, env.soc, etc.).
    Kept as a free function (not a method) so it has no hidden state beyond
    what's passed in -- easy to unit test in isolation.
    """
    from environment.road_network import shortest_path_distance, nearest_charging_station

    neighbors = sorted(env.graph.successors(env.current_node))

    dist_to_dest = shortest_path_distance(env.graph, env.current_node, env.destination_node)
    if dist_to_dest == float("inf"):
        dist_to_dest = env._graph_diameter_km

    cs_node, cs_dist = nearest_charging_station(env.graph, env.current_node)
    if cs_dist == float("inf"):
        cs_dist = env._graph_diameter_km
    cs_available, cs_price = 1.0, 0.0
    if cs_node is not None:
        cs_data = env.graph.nodes[cs_node]
        cs_available = 1.0 if cs_data.get("available", True) else 0.0
        cs_price = cs_data.get("price_per_kwh", 0.0)

    traffic_slots = [0.0] * MAX_NEIGHBORS
    energy_slots = [0.0] * MAX_NEIGHBORS
    for i in range(MAX_NEIGHBORS):
        if i < len(neighbors):
            edge = env.graph.edges[env.current_node, neighbors[i]]
            traffic_slots[i] = edge["traffic_level"]
            energy_slots[i] = edge["energy_consumption"] / env.battery_capacity

    battery_risk = 1.0 if env.soc < env.env_cfg["critical_soc"] else 0.0
    steps_remaining_fraction = max(0.0, (env.max_steps - env.steps_taken) / env.max_steps)

    obs = np.array(
        [
            env.current_node / (env.num_nodes - 1),
            env.destination_node / (env.num_nodes - 1),
            env.soc,
            (env.soc * env.battery_capacity) / env.battery_capacity,
            dist_to_dest / env._graph_diameter_km,
            cs_dist / env._graph_diameter_km,
            cs_available,
            cs_price / env._max_price_seen,
            *traffic_slots,
            *energy_slots,
            battery_risk,
            steps_remaining_fraction,
        ],
        dtype=np.float32,
    )
    return np.clip(obs, -1.0, 1.0)


def describe_observation(obs: np.ndarray) -> dict:
    """Human-readable dict version of a raw observation vector, for explainability panels."""
    return {name: round(float(val), 4) for name, val in zip(OBS_FIELD_NAMES, obs)}