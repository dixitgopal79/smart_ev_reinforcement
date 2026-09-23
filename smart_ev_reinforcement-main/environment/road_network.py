"""
environment/road_network.py

Builds a synthetic but realistic road network using NetworkX, themed as a
mid-sized Indian city (Bengaluru-style locality names) so the demo/dashboard
feels grounded rather than abstract "Node 0, Node 1...".

- 16 intersection nodes (0-15), each with a human-readable `name`
- 4 of them are charging stations: Indiranagar, Electronic City, Yeshwanthpur, Hebbal
- Directed graph (asymmetric traffic/cost per direction, like real one-way effects)
- Multiple independent paths exist between any start/destination pair so the
  RL agent genuinely has route choices -- shortest path is NOT the only option.
- Each road also gets a `road_type` (highway / arterial / city_road) purely
  for flavor in the visualizations; it does not change the reward math.

Each edge carries:
    distance_km        : float, physical road length
    travel_time_min     : float, expected travel time
    traffic_level        : float in [0,1], current congestion level
    energy_consumption   : float, kWh required to traverse
    road_cost             : float, toll/wear cost associated with the road
    congestion_factor     : float in [0,1], used directly by the reward fn
    road_type              : str, "highway" | "arterial" | "city_road" (display only)

Charging station nodes carry:
    is_charging_station : bool
    price_per_kwh        : float, current electricity price at that station
    max_power_kw          : float, charger power rating
    available             : bool, whether it currently has a free slot
"""

import random
import networkx as nx

NODE_NAMES = {
    0: "Whitefield",
    1: "Marathahalli",
    2: "KR Puram",
    3: "Indiranagar",       # charging station
    4: "Domlur",
    5: "MG Road",
    6: "Koramangala",
    7: "Electronic City",   # charging station
    8: "BTM Layout",
    9: "Jayanagar",
    10: "Banashankari",
    11: "Yeshwanthpur",     # charging station
    12: "Malleshwaram",
    13: "Rajajinagar",
    14: "Hebbal",           # charging station
    15: "Manyata Tech Park",
}

CHARGING_STATIONS = [3, 7, 11, 14]
NUM_NODES = 16
START_DEFAULT = 0
DESTINATION_DEFAULT = 8

ROAD_TYPES = ["highway", "arterial", "city_road"]


def build_road_network(seed: int = 42) -> nx.DiGraph:
    """Builds and returns the synthetic EV road network as a directed graph."""
    rng = random.Random(seed)
    G = nx.DiGraph()

    for node in range(NUM_NODES):
        is_cs = node in CHARGING_STATIONS
        G.add_node(
            node,
            name=NODE_NAMES[node],
            is_charging_station=is_cs,
            price_per_kwh=round(rng.uniform(7.0, 13.0), 2) if is_cs else 0.0,
            max_power_kw=round(rng.choice([30.0, 50.0, 60.0, 90.0]), 1) if is_cs else 0.0,
            available=True if is_cs else False,
        )

    # Hand-designed, well-connected edge list. Guarantees several independent
    # paths from START_DEFAULT (Whitefield) to DESTINATION_DEFAULT (BTM Layout),
    # deliberately routed through DIFFERENT charging stations so the agent has
    # to weigh distance vs. congestion vs. charging economics.
    base_edges = [
        (0, 1), (1, 0),
        (1, 2), (2, 1),
        (1, 4), (4, 1),
        (2, 3), (3, 2),
        (4, 3), (3, 4),
        (4, 5), (5, 4),
        (3, 5), (5, 3),
        (5, 6), (6, 5),
        (5, 12), (12, 5),
        (6, 7), (7, 6),
        (6, 8), (8, 6),
        (6, 9), (9, 6),
        (7, 8), (8, 7),
        (8, 9), (9, 8),
        (9, 10), (10, 9),
        (10, 8), (8, 10),
        (12, 13), (13, 12),
        (12, 14), (14, 12),
        (13, 9), (9, 13),
        (14, 11), (11, 14),
        (14, 15), (15, 14),
        (15, 0), (0, 15),
        (11, 12), (12, 11),
        (2, 14), (14, 2),
        (3, 6), (6, 3),
    ]

    for u, v in base_edges:
        distance_km = round(rng.uniform(2.0, 9.5), 2)
        traffic_level = round(rng.uniform(0.05, 0.95), 2)
        congestion_factor = traffic_level
        road_type = rng.choice(ROAD_TYPES)
        base_speed_kmph = {"highway": 65.0, "arterial": 45.0, "city_road": 30.0}[road_type]
        travel_time_min = round((distance_km / base_speed_kmph) * 60 * (1 + traffic_level), 2)
        energy_consumption = round(distance_km * 0.18 * (1 + 0.4 * traffic_level), 3)
        road_cost = round(distance_km * rng.uniform(0.5, 1.5), 2)

        G.add_edge(
            u, v,
            distance_km=distance_km,
            travel_time_min=travel_time_min,
            traffic_level=traffic_level,
            energy_consumption=energy_consumption,
            road_cost=road_cost,
            congestion_factor=congestion_factor,
            road_type=road_type,
        )

    return G


def get_charging_stations(G: nx.DiGraph):
    """Returns list of node ids that are charging stations."""
    return [n for n, d in G.nodes(data=True) if d.get("is_charging_station")]


def shortest_path_distance(G: nx.DiGraph, source: int, target: int) -> float:
    """Graph-distance helper (km) used for the progress_reward shaping term."""
    try:
        return nx.shortest_path_length(G, source, target, weight="distance_km")
    except nx.NetworkXNoPath:
        return float("inf")


def nearest_charging_station(G: nx.DiGraph, node: int):
    """Returns (station_node, distance_km) of the nearest charger to `node`."""
    best_node, best_dist = None, float("inf")
    for cs in get_charging_stations(G):
        try:
            d = nx.shortest_path_length(G, node, cs, weight="distance_km")
        except nx.NetworkXNoPath:
            continue
        if d < best_dist:
            best_node, best_dist = cs, d
    return best_node, best_dist


def node_name(node_id: int) -> str:
    return NODE_NAMES.get(node_id, f"Node {node_id}")


if __name__ == "__main__":
    graph = build_road_network()
    print(f"Nodes: {graph.number_of_nodes()}, Edges: {graph.number_of_edges()}")
    print("Charging stations:", [(n, node_name(n)) for n in get_charging_stations(graph)])
    path = nx.shortest_path(graph, START_DEFAULT, DESTINATION_DEFAULT, weight="distance_km")
    print("Shortest path:", [node_name(n) for n in path])