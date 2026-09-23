"""
SMART EV-RL
Rule-Based EV Routing Baseline

Strategy:
1. Try shortest route to destination.
2. Monitor estimated battery requirement.
3. If direct route is not feasible, go to a
   reachable charging station.
4. Charge and continue to destination.
"""

from typing import Dict, Any


# ============================================================
# DIJKSTRA
# ============================================================

def _shortest_path(graph, start, target):

    distances = {
        node: float("inf")
        for node in graph.nodes
    }

    previous = {
        node: None
        for node in graph.nodes
    }

    distances[start] = 0.0

    remaining = set(graph.nodes)

    while remaining:

        current = min(
            remaining,
            key=lambda n: distances[n]
        )

        remaining.remove(current)

        if distances[current] == float("inf"):
            break

        if current == target:
            break

        for neighbor in graph.neighbors(current):

            if neighbor not in remaining:
                continue

            edge = graph.edges[current, neighbor]

            distance = float(
                edge.get(
                    "distance_km",
                    1.0
                )
            )

            new_distance = (
                distances[current]
                + distance
            )

            if new_distance < distances[neighbor]:

                distances[neighbor] = new_distance
                previous[neighbor] = current

    if distances[target] == float("inf"):
        return []

    route = []

    current = target

    while current is not None:

        route.append(current)

        if current == start:
            break

        current = previous[current]

    route.reverse()

    return route


# ============================================================
# NODE NAME
# ============================================================

def _node_name(graph, node):

    return str(
        graph.nodes[node].get(
            "name",
            f"N{node}"
        )
    )


# ============================================================
# ROUTE METRICS
# ============================================================

def _metrics(graph, route):

    distance = 0.0
    travel_time = 0.0
    energy = 0.0

    for a, b in zip(
        route[:-1],
        route[1:]
    ):

        edge = graph.edges[a, b]

        distance += float(
            edge.get(
                "distance_km",
                0.0
            )
        )

        travel_time += float(
            edge.get(
                "travel_time_min",
                0.0
            )
        )

        energy += float(
            edge.get(
                "energy_consumption",
                0.0
            )
        )

    return (
        distance,
        travel_time,
        energy
    )


# ============================================================
# FIND CHARGERS
# ============================================================

def _get_chargers(graph, cfg):

    env_cfg = cfg.get(
        "environment",
        {}
    )

    chargers = env_cfg.get(
        "charging_nodes",
        env_cfg.get(
            "charger_nodes",
            []
        )
    )

    valid = []

    for node in chargers:

        try:
            node = int(node)
        except (TypeError, ValueError):
            continue

        if node in graph.nodes:
            valid.append(node)

    # Automatic graph detection
    if not valid:

        for node in graph.nodes:

            data = graph.nodes[node]

            if data.get(
                "charging_station",
                False
            ):
                valid.append(node)

            elif data.get(
                "is_charger",
                False
            ):
                valid.append(node)

    return list(dict.fromkeys(valid))


# ============================================================
# CHOOSE BEST CHARGER
# ============================================================

def _choose_charger(
    graph,
    current_node,
    destination_node,
    chargers
):

    best = None
    best_score = float("inf")

    for charger in chargers:

        to_charger = _shortest_path(
            graph,
            current_node,
            charger
        )

        from_charger = _shortest_path(
            graph,
            charger,
            destination_node
        )

        if not to_charger:
            continue

        if not from_charger:
            continue

        d1, _, _ = _metrics(
            graph,
            to_charger
        )

        d2, _, _ = _metrics(
            graph,
            from_charger
        )

        score = d1 + d2

        if score < best_score:

            best_score = score
            best = charger

    return best


# ============================================================
# MAIN RULE-BASED EPISODE
# ============================================================

def run_rule_based_episode(
    graph,
    cfg,
    start_node: int,
    destination_node: int,
    initial_soc: float
) -> Dict[str, Any]:

    env_cfg = cfg.get(
        "environment",
        {}
    )

    battery_capacity = float(
        env_cfg.get(
            "battery_capacity_kwh",
            60.0
        )
    )

    # --------------------------------------------------------
    # Direct shortest route
    # --------------------------------------------------------

    direct_route = _shortest_path(
        graph,
        start_node,
        destination_node
    )

    if not direct_route:

        return {
            "algorithm": "RuleBased",
            "success": False,
            "route": [start_node],
            "route_names": [
                _node_name(
                    graph,
                    start_node
                )
            ],
            "total_distance": 0.0,
            "total_time": 0.0,
            "energy_consumed": 0.0,
            "charging_cost": 0.0,
            "failure_reason": (
                "No route to destination."
            )
        }

    direct_distance, direct_time, direct_energy = (
        _metrics(
            graph,
            direct_route
        )
    )

    available_energy = (
        float(initial_soc)
        * battery_capacity
    )

    # --------------------------------------------------------
    # Direct trip possible
    # --------------------------------------------------------

    if direct_energy <= available_energy:

        return {
            "algorithm": "RuleBased",
            "success": True,
            "route": direct_route,
            "route_names": [
                _node_name(
                    graph,
                    n
                )
                for n in direct_route
            ],
            "total_distance": round(
                direct_distance,
                2
            ),
            "total_time": round(
                direct_time,
                2
            ),
            "energy_consumed": round(
                direct_energy,
                3
            ),
            "charging_cost": 0.0,
            "failure_reason": ""
        }

    # --------------------------------------------------------
    # Need charging
    # --------------------------------------------------------

    chargers = _get_chargers(
        graph,
        cfg
    )

    if not chargers:

        return {
            "algorithm": "RuleBased",
            "success": False,
            "route": direct_route,
            "route_names": [
                _node_name(
                    graph,
                    n
                )
                for n in direct_route
            ],
            "total_distance": round(
                direct_distance,
                2
            ),
            "total_time": round(
                direct_time,
                2
            ),
            "energy_consumed": round(
                direct_energy,
                3
            ),
            "charging_cost": 0.0,
            "failure_reason": (
                "Battery insufficient and "
                "no charging station available."
            )
        }

    # --------------------------------------------------------
    # Choose practical charger
    # --------------------------------------------------------

    charger = _choose_charger(
        graph,
        start_node,
        destination_node,
        chargers
    )

    if charger is None:

        return {
            "algorithm": "RuleBased",
            "success": False,
            "route": [start_node],
            "route_names": [
                _node_name(
                    graph,
                    start_node
                )
            ],
            "total_distance": 0.0,
            "total_time": 0.0,
            "energy_consumed": 0.0,
            "charging_cost": 0.0,
            "failure_reason": (
                "No reachable charging station."
            )
        }

    # --------------------------------------------------------
    # Route to charger
    # --------------------------------------------------------

    route_to_charger = _shortest_path(
        graph,
        start_node,
        charger
    )

    route_after_charge = _shortest_path(
        graph,
        charger,
        destination_node
    )

    if not route_to_charger:

        return {
            "algorithm": "RuleBased",
            "success": False,
            "route": [start_node],
            "route_names": [
                _node_name(
                    graph,
                    start_node
                )
            ],
            "total_distance": 0.0,
            "total_time": 0.0,
            "energy_consumed": 0.0,
            "charging_cost": 0.0,
            "failure_reason": (
                "Cannot reach charger."
            )
        }

    if not route_after_charge:

        return {
            "algorithm": "RuleBased",
            "success": False,
            "route": route_to_charger,
            "route_names": [
                _node_name(
                    graph,
                    n
                )
                for n in route_to_charger
            ],
            "total_distance": 0.0,
            "total_time": 0.0,
            "energy_consumed": 0.0,
            "charging_cost": 0.0,
            "failure_reason": (
                "Charger cannot reach destination."
            )
        }

    # --------------------------------------------------------
    # Check charger reachability
    # --------------------------------------------------------

    charger_distance, charger_time, charger_energy = (
        _metrics(
            graph,
            route_to_charger
        )
    )

    if charger_energy > available_energy:

        return {
            "algorithm": "RuleBased",
            "success": False,
            "route": route_to_charger,
            "route_names": [
                _node_name(
                    graph,
                    n
                )
                for n in route_to_charger
            ],
            "total_distance": round(
                charger_distance,
                2
            ),
            "total_time": round(
                charger_time,
                2
            ),
            "energy_consumed": round(
                charger_energy,
                3
            ),
            "charging_cost": 0.0,
            "failure_reason": (
                "Battery depleted before "
                "reaching charger."
            )
        }

    # --------------------------------------------------------
    # Complete route
    # --------------------------------------------------------

    full_route = (
        route_to_charger
        + route_after_charge[1:]
    )

    total_distance, total_time, total_energy = (
        _metrics(
            graph,
            full_route
        )
    )

    # --------------------------------------------------------
    # Charging cost
    # --------------------------------------------------------

    charging_price = float(
        env_cfg.get(
            "charging_price_per_kwh",
            0.20
        )
    )

    charging_energy = max(
        0.0,
        battery_capacity
        - (
            initial_soc
            * battery_capacity
        )
    )

    charging_cost = (
        charging_energy
        * charging_price
    )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    return {
        "algorithm": "RuleBased",
        "success": True,
        "route": full_route,
        "route_names": [
            _node_name(
                graph,
                n
            )
            for n in full_route
        ],
        "total_distance": round(
            total_distance,
            2
        ),
        "total_time": round(
            total_time,
            2
        ),
        "energy_consumed": round(
            total_energy,
            3
        ),
        "charging_cost": round(
            charging_cost,
            2
        ),
        "failure_reason": ""
    }


# ============================================================
# MANUAL TEST
# ============================================================

if __name__ == "__main__":

    import yaml

    from environment.road_network import (
        build_road_network
    )

    with open(
        "config.yaml",
        "r"
    ) as f:

        cfg = yaml.safe_load(f)

    graph = build_road_network(
        seed=cfg["network"]["seed"]
    )

    result = run_rule_based_episode(
        graph,
        cfg,
        cfg["network"]["start_node"],
        cfg["network"]["destination_node"],
        cfg["environment"]["initial_soc"]
    )

    print(result)