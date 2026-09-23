"""
baselines/shortest_path.py

NOT Reinforcement Learning. Classic Dijkstra shortest path, optimizing
distance only, with no awareness of battery, charging cost, or traffic.
Used purely as a comparison baseline against PPO/DQN.

If the EV would run out of battery before reaching the destination on the
distance-optimal path, this baseline greedily detours to the nearest
charging station it can still reach, charges fully, then resumes -- this
is the minimum "doesn't strand the car" behavior a non-RL planner needs,
but it does NOT reason about cost/traffic/detour length like the RL agent
or the rule-based baseline do.
"""

import networkx as nx

from environment.road_network import (
    build_road_network,
    node_name,
    nearest_charging_station,
)
from environment.charging import simulate_charge_step


def run_shortest_path_episode(graph, cfg, start_node, destination_node, initial_soc):
    env_cfg = cfg["environment"]
    battery_capacity = env_cfg["battery_capacity_kwh"]
    soc = initial_soc

    try:
        path = nx.shortest_path(graph, start_node, destination_node, weight="distance_km")
    except nx.NetworkXNoPath:
        return _fail_result(start_node, "No path exists in the graph")

    route = [start_node]
    total_distance = 0.0
    total_time = 0.0
    total_energy = 0.0
    total_cost = 0.0
    charging_stops = 0
    log = []

    node = start_node
    idx = 1
    steps_guard = 0
    while node != destination_node and steps_guard < 200:
        steps_guard += 1
        next_node = path[idx]
        edge = graph.edges[node, next_node]
        energy_needed = edge["energy_consumption"]

        if energy_needed / battery_capacity > soc:
            cs_node, _ = nearest_charging_station(graph, node)
            if cs_node is None:
                return _fail_result(node, "Battery depleted, no reachable charger", route, total_distance,
                                     total_time, total_energy, total_cost, charging_stops)
            try:
                detour = nx.shortest_path(graph, node, cs_node, weight="distance_km")
            except nx.NetworkXNoPath:
                return _fail_result(node, "Battery depleted, charger unreachable", route, total_distance,
                                     total_time, total_energy, total_cost, charging_stops)

            for a, b in zip(detour[:-1], detour[1:]):
                e = graph.edges[a, b]
                if e["energy_consumption"] / battery_capacity > soc:
                    return _fail_result(a, "Battery depleted en route to charger", route, total_distance,
                                         total_time, total_energy, total_cost, charging_stops)
                soc -= e["energy_consumption"] / battery_capacity
                total_distance += e["distance_km"]
                total_time += e["travel_time_min"]
                total_energy += e["energy_consumption"]
                route.append(b)

            node_data = graph.nodes[cs_node]
            while soc < 0.95:
                result = simulate_charge_step(
                    soc=soc, battery_capacity_kwh=battery_capacity,
                    max_charging_power_kw=env_cfg["max_charging_power"],
                    charging_efficiency=env_cfg["charging_efficiency"],
                    price_per_kwh=node_data["price_per_kwh"],
                    low_soc_threshold=env_cfg["low_soc_threshold"],
                )
                soc = result.soc_after
                total_cost += result.cost
            charging_stops += 1

            try:
                remainder = nx.shortest_path(graph, cs_node, destination_node, weight="distance_km")
            except nx.NetworkXNoPath:
                return _fail_result(cs_node, "No path from charger to destination", route, total_distance,
                                     total_time, total_energy, total_cost, charging_stops)
            path = remainder
            node = cs_node
            idx = 1
            continue

        soc -= energy_needed / battery_capacity
        total_distance += edge["distance_km"]
        total_time += edge["travel_time_min"]
        total_energy += edge["energy_consumption"]
        route.append(next_node)
        log.append({"from": node, "to": next_node, "soc": round(soc, 4)})
        node = next_node
        idx += 1

    success = node == destination_node
    return {
        "algorithm": "Shortest Path",
        "success": success,
        "route": route,
        "route_names": [node_name(n) for n in route],
        "total_distance": round(total_distance, 2),
        "total_time": round(total_time, 2),
        "energy_consumed": round(total_energy, 3),
        "charging_cost": round(total_cost, 2),
        "final_soc": round(soc, 4),
        "charging_stops": charging_stops,
    }


def _fail_result(node, reason, route=None, total_distance=0.0, total_time=0.0,
                  total_energy=0.0, total_cost=0.0, charging_stops=0):
    return {
        "algorithm": "Shortest Path",
        "success": False,
        "route": route or [node],
        "route_names": [node_name(n) for n in (route or [node])],
        "total_distance": round(total_distance, 2),
        "total_time": round(total_time, 2),
        "energy_consumed": round(total_energy, 3),
        "charging_cost": round(total_cost, 2),
        "final_soc": 0.0,
        "charging_stops": charging_stops,
        "failure_reason": reason,
    }


if __name__ == "__main__":
    import yaml
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    graph = build_road_network(seed=cfg["network"]["seed"])
    result = run_shortest_path_episode(
        graph, cfg, cfg["network"]["start_node"], cfg["network"]["destination_node"],
        cfg["environment"]["initial_soc"],
    )
    print(result)