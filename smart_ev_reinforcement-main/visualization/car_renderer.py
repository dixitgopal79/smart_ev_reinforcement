"""
visualization/car_renderer.py

Draws a convincing top-down EV as a set of filled Plotly vector shapes
(body, windshield, 4 wheels, headlights, taillights, soft shadow) rather
than a dot/emoji/plain marker. The whole car is rotated to match the
current heading (degrees, 0 = facing east/+x) so it visibly points the
direction it's driving, and re-drawn every animation frame.

No external SVG/image files needed -- everything is pure coordinate math,
so this drops straight into any Plotly figure with zero asset management.
"""

import math
import plotly.graph_objects as go

CAR_LENGTH = 0.55
CAR_WIDTH = 0.30


def _rotate_translate(points, heading_deg, cx, cy):
    theta = math.radians(heading_deg)
    c, s = math.cos(theta), math.sin(theta)
    return [(x * c - y * s + cx, x * s + y * c + cy) for x, y in points]


def _closed(points):
    return points + [points[0]]


def car_traces(x: float, y: float, heading_deg: float, color: str = "#00E5A8",
                scale: float = 1.0, name: str = "EV"):
    """
    Returns a list of go.Scatter traces that together render one top-down
    car centered at (x, y), rotated to `heading_deg`, tinted `color`.
    Layer order (append to figure in this order): shadow -> body -> wheels
    -> windshield -> lights, so later ones draw on top.
    """
    L, W = CAR_LENGTH * scale, CAR_WIDTH * scale
    traces = []

    shadow_local = [
        (-L / 2 * 1.05, -W / 2 * 1.2), (L / 2 * 1.05, -W / 2 * 1.2),
        (L / 2 * 1.05, W / 2 * 1.2), (-L / 2 * 1.05, W / 2 * 1.2),
    ]
    shadow_pts = _rotate_translate(shadow_local, heading_deg, x, y - 0.04)
    sx, sy = zip(*_closed(shadow_pts))
    traces.append(go.Scatter(x=sx, y=sy, mode="lines", fill="toself",
                              fillcolor="rgba(0,0,0,0.25)", line=dict(width=0),
                              hoverinfo="skip", showlegend=False))

    body_local = [
        (-L / 2, -W / 2 * 0.85),
        (-L / 2 * 0.6, -W / 2),
        (L / 2 * 0.35, -W / 2),
        (L / 2, -W / 2 * 0.35),
        (L / 2, W / 2 * 0.35),
        (L / 2 * 0.35, W / 2),
        (-L / 2 * 0.6, W / 2),
        (-L / 2, W / 2 * 0.85),
    ]
    body_pts = _rotate_translate(body_local, heading_deg, x, y)
    bx, by = zip(*_closed(body_pts))
    traces.append(go.Scatter(x=bx, y=by, mode="lines", fill="toself",
                              fillcolor=color, line=dict(color="rgba(0,0,0,0.6)", width=1.2),
                              hoverinfo="text", text=name, showlegend=False))

    wheel_w, wheel_l = W * 0.16, L * 0.22
    wheel_offsets = [
        (L * 0.28, W / 2 * 0.9), (L * 0.28, -W / 2 * 0.9),
        (-L * 0.28, W / 2 * 0.9), (-L * 0.28, -W / 2 * 0.9),
    ]
    for ox, oy in wheel_offsets:
        wheel_local = [
            (ox - wheel_l / 2, oy - wheel_w / 2), (ox + wheel_l / 2, oy - wheel_w / 2),
            (ox + wheel_l / 2, oy + wheel_w / 2), (ox - wheel_l / 2, oy + wheel_w / 2),
        ]
        wp = _rotate_translate(wheel_local, heading_deg, x, y)
        wx, wy = zip(*_closed(wp))
        traces.append(go.Scatter(x=wx, y=wy, mode="lines", fill="toself",
                                  fillcolor="#1a1a1a", line=dict(width=0),
                                  hoverinfo="skip", showlegend=False))

    windshield_local = [
        (L * 0.05, -W / 2 * 0.55), (L * 0.32, -W / 2 * 0.3),
        (L * 0.32, W / 2 * 0.3), (L * 0.05, W / 2 * 0.55),
    ]
    ws_pts = _rotate_translate(windshield_local, heading_deg, x, y)
    wsx, wsy = zip(*_closed(ws_pts))
    traces.append(go.Scatter(x=wsx, y=wsy, mode="lines", fill="toself",
                              fillcolor="rgba(180,225,255,0.85)", line=dict(width=0),
                              hoverinfo="skip", showlegend=False))

    head_local = [(L / 2 * 0.95, -W / 2 * 0.55), (L / 2 * 0.95, W / 2 * 0.55)]
    hp = _rotate_translate(head_local, heading_deg, x, y)
    hx, hy = zip(*hp)
    traces.append(go.Scatter(x=hx, y=hy, mode="markers",
                              marker=dict(size=6 * scale, color="#FFF7B0",
                                          line=dict(color="#8a8a00", width=0.5)),
                              hoverinfo="skip", showlegend=False))

    tail_local = [(-L / 2 * 0.95, -W / 2 * 0.55), (-L / 2 * 0.95, W / 2 * 0.55)]
    tp = _rotate_translate(tail_local, heading_deg, x, y)
    tx, ty = zip(*tp)
    traces.append(go.Scatter(x=tx, y=ty, mode="markers",
                              marker=dict(size=5 * scale, color="#FF4444",
                                          line=dict(color="#660000", width=0.5)),
                              hoverinfo="skip", showlegend=False))

    arrow_local = [(L / 2 * 1.15, 0), (L / 2 * 1.45, -W / 4), (L / 2 * 1.45, W / 4)]
    ap = _rotate_translate(arrow_local, heading_deg, x, y)
    ax, ay = zip(*_closed(ap))
    traces.append(go.Scatter(x=ax, y=ay, mode="lines", fill="toself",
                              fillcolor="rgba(0,229,168,0.55)", line=dict(width=0),
                              hoverinfo="skip", showlegend=False))

    return traces