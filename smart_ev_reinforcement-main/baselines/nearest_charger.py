"""
SMART EV-RL
Nearest Charger Baseline

Chooses the nearest charging station when the EV
needs charging, then continues toward the destination.
"""

from typing import Dict, Any


def _battery_capacity(cfg):
    return float(
        cfg.get("environment", {})
        .get("battery_capacity_kwh", 60.0)
    )


def _charging_threshold(cfg):
    return float(
        cfg.get("environment", {})
        .get("charging_threshold", 0.25)
    )


def _node_name(graph, node):
    return str(
        graph.nodes[node].get(
            "name",
            f"N{node}"
        )
    )


def _shortest_path(graph, start, target):
    """
    Simple Dijkstra using distance_km.
    """

    distances = {
        n: float("inf")
        for n in graph.nodes
    }

    previous = {
        n: None
        for n in graph.nodes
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

        for neighbour in graph.neighbors(current):

            if neighbour not in remaining:
                continue

            edge = graph.edges[current, neighbour]

            distance = float(
                edge.get("distance_km", 1.0)
            )

            candidate = (
                distances[current] + distance
            )

            if candidate < distances[neighbour]:

                distances[neighbour] = candidate
                previous[neighbour] = current

    if distances[target] == float("inf"):
        return []

    path = []
    current = target

    while current is not None:

        path.append(current)

        if current == start:
            break

        current = previous[current]

    path.reverse()

    return path


def _nearest_charger(graph, current_node, chargers):
    """
    Find the charger having the shortest road distance.
    """

    best_charger = None
    best_distance = float("inf")

    for charger in chargers:

        path = _shortest_path(
            graph,
            current_node,
            charger
        )

        if not path:
            continue

        distance = 0.0

        for a, b in zip(
            path[:-1],
            path[1:]
        ):

            distance += float(
                graph.edges[a, b].get(
                    "distance_km",
                    0.0
                )
            )

        if distance < best_distance:

            best_distance = distance
            best_charger = charger

    return best_charger


def _edge_metrics(graph, route):

    total_distance = 0.0
    total_time = 0.0
    total_energy = 0.0

    for a, b in zip(
        route[:-1],
        route[1:]
    ):

        edge = graph.edges[a, b]

        total_distance += float(
            edge.get(
                "distance_km",
                0.0
            )
        )

        total_time += float(
            edge.get(
                "travel_time_min",
                0.0
            )
        )

        total_energy += float(
            edge.get(
                "energy_consumption",
                0.0
            )
        )

    return (
        total_distance,
        total_time,
        total_energy
    )


def run_nearest_charger_episode(
    graph,
    cfg,
    start_node: int,
    destination_node: int,
    initial_soc: float
) -> Dict[str, Any]:

    battery_capacity = _battery_capacity(cfg)
    threshold = _charging_threshold(cfg)

    # --------------------------------------------------------
    # Charger nodes
    # --------------------------------------------------------

    environment_cfg = cfg.get(
        "environment",
        {}
    )

    chargers = environment_cfg.get(
        "charging_nodes",
        environment_cfg.get(
            "charger_nodes",
            []
        )
    )

    # Convert to integers where possible
    chargers = [
        int(x)
        for x in chargers
        if x in graph.nodes or str(x).isdigit()
    ]

    chargers = [
        x for x in chargers
        if x in graph.nodes
    ]

    # If config doesn't specify chargers,
    # detect nodes with charger attribute.
    if not chargers:

        for node in graph.nodes:

            data = graph.nodes[node]

            if data.get(
                "charging_station",
                False
            ):

                chargers.append(node)

    # --------------------------------------------------------
    # No charger available
    # --------------------------------------------------------

    if not chargers:

        route = _shortest_path(
            graph,
            start_node,
            destination_node
        )

        if not route:

            return {
                "algorithm": "NearestCharger",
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
                "failure_reason": "No charging stations found."
            }

        distance, time, energy = _edge_metrics(
            graph,
            route
        )

        available_energy = (
            initial_soc
            * battery_capacity
        )

        if energy > available_energy:

            return {
                "algorithm": "NearestCharger",
                "success": False,
                "route": route,
                "route_names": [
                    _node_name(graph, n)
                    for n in route
                ],
                "total_distance": round(
                    distance,
                    2
                ),
                "total_time": round(
                    time,
                    2
                ),
                "energy_consumed": round(
                    energy,
                    3
                ),
                "charging_cost": 0.0,
                "failure_reason": (
                    "Battery insufficient and "
                    "no charger available."
                )
            }

        return {
            "algorithm": "NearestCharger",
            "success": route[-1] == destination_node,
            "route": route,
            "route_names": [
                _node_name(graph, n)
                for n in route
            ],
            "total_distance": round(
                distance,
                2
            ),
            "total_time": round(
                time,
                2
            ),
            "energy_consumed": round(
                energy,
                3
            ),
            "charging_cost": 0.0,
            "failure_reason": ""
        }

    # --------------------------------------------------------
    # Main route
    # --------------------------------------------------------

    route_to_destination = _shortest_path(
        graph,
        start_node,
        destination_node
    )

    if not route_to_destination:

        return {
            "algorithm": "NearestCharger",
            "success": False,
            "route": [start_node],
            "route_names": [
                _node_name(graph, start_node)
            ],
            "total_distance": 0.0,
            "total_time": 0.0,
            "energy_consumed": 0.0,
            "charging_cost": 0.0,
            "failure_reason": "No route to destination."
        }

    # --------------------------------------------------------
    # First determine if direct trip is possible
    # --------------------------------------------------------

    direct_distance, direct_time, direct_energy = (
        _edge_metrics(
            graph,
            route_to_destination
        )
    )

    available_energy = (
        initial_soc
        * battery_capacity
    )

    if direct_energy <= available_energy:

        return {
            "algorithm": "NearestCharger",
            "success": True,
            "route": route_to_destination,
            "route_names": [
                _node_name(graph, n)
                for n in route_to_destination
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

    charger = _nearest_charger(
        graph,
        start_node,
        chargers
    )

    if charger is None:

        return {
            "algorithm": "NearestCharger",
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
                "Unable to reach a charging station."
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

    route_from_charger = _shortest_path(
        graph,
        charger,
        destination_node
    )

    if not route_to_charger or not route_from_charger:

        return {
            "algorithm": "NearestCharger",
            "success": False,
            "route": route_to_charger or [start_node],
            "route_names": [
                _node_name(
                    graph,
                    n
                )
                for n in (
                    route_to_charger
                    or [start_node]
                )
            ],
            "total_distance": 0.0,
            "total_time": 0.0,
            "energy_consumed": 0.0,
            "charging_cost": 0.0,
            "failure_reason": (
                "Could not construct charger route."
            )
        }

    # Avoid duplicating charger node
    full_route = (
        route_to_charger
        + route_from_charger[1:]
    )

    total_distance, total_time, total_energy = (
        _edge_metrics(
            graph,
            full_route
        )
    )

    # --------------------------------------------------------
    # Charging
    # --------------------------------------------------------

    charging_energy = max(
        0.0,
        battery_capacity
        - (
            initial_soc
            * battery_capacity
        )
    )

    price_per_kwh = float(
        cfg.get(
            "environment",
            {}
        ).get(
            "charging_price_per_kwh",
            0.20
        )
    )

    charging_cost = (
        charging_energy
        * price_per_kwh
    )

    # --------------------------------------------------------
    # Battery feasibility
    # --------------------------------------------------------

    charger_leg_distance, charger_leg_time, charger_leg_energy = (
        _edge_metrics(
            graph,
            route_to_charger
        )
    )

    if charger_leg_energy > (
        initial_soc
        * battery_capacity
    ):

        return {
            "algorithm": "NearestCharger",
            "success": False,
            "route": route_to_charger,
            "route_names": [
                _node_name(graph, n)
                for n in route_to_charger
            ],
            "total_distance": round(
                charger_leg_distance,
                2
            ),
            "total_time": round(
                charger_leg_time,
                2
            ),
            "energy_consumed": round(
                charger_leg_energy,
                3
            ),
            "charging_cost": 0.0,
            "failure_reason": (
                "Battery depleted before reaching charger."
            )
        }

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    return {
        "algorithm": "NearestCharger",
        "success": True,
        "route": full_route,
        "route_names": [
            _node_name(graph, n)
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

    result = run_nearest_charger_episode(
        graph,
        cfg,
        cfg["network"]["start_node"],
        cfg["network"]["destination_node"],
        cfg["environment"]["initial_soc"]
    )

    print(result)