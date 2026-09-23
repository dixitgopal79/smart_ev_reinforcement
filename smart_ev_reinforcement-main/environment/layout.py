"""
environment/layout.py

Visual-only layer (does not affect RL training/reward at all): assigns each
of the 16 graph nodes a 2D position that roughly mirrors real Bengaluru
geography, and turns each straight graph edge into a gently curved road
polyline so the map doesn't look like a plain node-link diagram.

Used exclusively by the Streamlit dashboard / visualization modules.
"""

import math
import numpy as np

NODE_POSITIONS = {
    0: (9.0, 4.0),     # Whitefield
    1: (7.0, 4.0),     # Marathahalli
    2: (8.0, 6.0),     # KR Puram
    3: (5.0, 5.0),     # Indiranagar (charging)
    4: (6.0, 4.5),     # Domlur
    5: (4.0, 4.0),     # MG Road
    6: (4.5, 2.0),     # Koramangala
    7: (5.0, -2.0),    # Electronic City (charging)
    8: (3.5, 0.0),     # BTM Layout
    9: (2.0, 0.5),     # Jayanagar
    10: (1.0, -0.5),   # Banashankari
    11: (0.0, 6.0),    # Yeshwanthpur (charging)
    12: (1.5, 5.0),    # Malleshwaram
    13: (0.5, 4.0),    # Rajajinagar
    14: (2.0, 7.5),    # Hebbal (charging)
    15: (4.0, 8.0),    # Manyata Tech Park
}


def edge_curve(u: int, v: int, n_points: int = 40, curvature: float = 0.15):
    """
    Returns an (n_points, 2) array tracing a gently curved road from node u
    to node v, using a single quadratic-bezier control point offset
    perpendicular to the straight line -- enough to avoid dead-straight
    roads without needing a full turn-by-turn road network.
    """
    x0, y0 = NODE_POSITIONS[u]
    x1, y1 = NODE_POSITIONS[v]

    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy) or 1e-6
    perp_x, perp_y = -dy / length, dx / length
    sign = 1 if (u < v) else -1
    offset = curvature * length * sign

    cx, cy = mx + perp_x * offset, my + perp_y * offset

    t = np.linspace(0, 1, n_points)
    x = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1
    y = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1
    return np.column_stack([x, y])


def curve_headings(curve: np.ndarray) -> np.ndarray:
    """Heading (degrees, 0 = facing +x/east) at each point of a curve, via finite differences."""
    dx = np.gradient(curve[:, 0])
    dy = np.gradient(curve[:, 1])
    return np.degrees(np.arctan2(dy, dx))


def build_route_trajectory(route_nodes, points_per_edge: int = 25):
    """
    Given an ordered list of node ids (a full route), returns:
        positions : (N, 2) array of interpolated (x, y) points along the
                    whole curved route, edge by edge
        headings   : (N,) array of heading in degrees at each point
        node_progress_idx : list of indices into `positions` where the EV
                    is exactly AT a route node (for syncing SOC/metrics)
    """
    all_points = []
    all_headings = []
    node_progress_idx = [0]
    running_length = 0

    for u, v in zip(route_nodes[:-1], route_nodes[1:]):
        curve = edge_curve(u, v, n_points=points_per_edge)
        headings = curve_headings(curve)
        if all_points:
            curve = curve[1:]  # avoid duplicating the shared node point
            headings = headings[1:]
        all_points.append(curve)
        all_headings.append(headings)
        running_length += len(curve)
        node_progress_idx.append(running_length - 1)  # index of the arrival point in the final array

    positions = np.vstack(all_points) if all_points else np.array(NODE_POSITIONS[route_nodes[0]]).reshape(1, 2)
    headings = np.concatenate(all_headings) if all_headings else np.array([0.0])
    return positions, headings, node_progress_idx