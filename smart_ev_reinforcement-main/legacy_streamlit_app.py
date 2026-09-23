"""
SMART EV-RL
============================================================
Reinforcement Learning based Electric Vehicle Route &
Charging Optimization Dashboard.

Features
--------
- Bengaluru-style EV road network
- PPO
- DQN
- Shortest Path baseline
- Nearest Charger baseline
- Rule Based baseline
- Real Gymnasium EV environment
- Real reward calculation
- Real penalty calculation
- Reward breakdown
- Penalty breakdown
- SOC tracking
- Charging events
- Route animation
- Reward graph
- Cumulative reward graph
- Penalty graph
- Step-by-step RL event log
- PPO/DQN training directly from dashboard
- Automatic model discovery
- Graceful error handling

Run:
    .\.venv\Scripts\python.exe -m streamlit run app.py
============================================================
"""

# ============================================================
# IMPORTS
# ============================================================

import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set

import streamlit as st
import pandas as pd
import plotly.graph_objects as go


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ============================================================
# PROJECT IMPORTS
# ============================================================

try:
    from environment.road_network import (
        build_road_network,
        node_name,
        NODE_NAMES,
        CHARGING_STATIONS,
    )

    from environment.layout import (
        NODE_POSITIONS,
        edge_curve,
        build_route_trajectory,
    )

    from visualization.car_renderer import car_traces

    from environment.ev_env import EVRoutingEnv

except Exception as e:
    st.error("❌ Project environment import failed.")
    st.code(traceback.format_exc())
    st.stop()


# ============================================================
# OPTIONAL BASELINES
# ============================================================

BASELINE_IMPORT_ERRORS = {}

try:
    from baselines.shortest_path import run_shortest_path_episode
except Exception as e:
    run_shortest_path_episode = None
    BASELINE_IMPORT_ERRORS["ShortestPath"] = str(e)

try:
    from baselines.nearest_charger import run_nearest_charger_episode
except Exception as e:
    run_nearest_charger_episode = None
    BASELINE_IMPORT_ERRORS["NearestCharger"] = str(e)

try:
    from baselines.rule_based import run_rule_based_episode
except Exception as e:
    run_rule_based_episode = None
    BASELINE_IMPORT_ERRORS["RuleBased"] = str(e)


# ============================================================
# STREAMLIT CONFIG
# ============================================================

st.set_page_config(
    page_title="Smart EV-RL",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
<style>

.stApp {
    background:
        radial-gradient(
            circle at 10% 0%,
            rgba(0, 229, 168, 0.08),
            transparent 28%
        ),
        radial-gradient(
            circle at 90% 100%,
            rgba(0, 150, 255, 0.07),
            transparent 28%
        ),
        #070910;
}

.block-container {
    padding-top: 1rem;
    padding-bottom: 2rem;
    max-width: 1700px;
}

h1, h2, h3 {
    letter-spacing: -0.5px;
}

.hero {
    padding: 22px 25px;
    border-radius: 18px;
    background:
        linear-gradient(
            135deg,
            rgba(12, 35, 29, 0.96),
            rgba(8, 14, 24, 0.96)
        );
    border: 1px solid rgba(0, 229, 168, 0.28);
    margin-bottom: 18px;
}

.hero-title {
    font-size: 38px;
    font-weight: 900;
    margin: 0;
}

.hero-subtitle {
    color: #91a0b7;
    margin-top: 5px;
    font-size: 14px;
}

.rl-badge {
    display: inline-block;
    padding: 5px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    margin-right: 5px;
    border: 1px solid rgba(0, 229, 168, 0.3);
    background: rgba(0, 229, 168, 0.10);
    color: #66f2be;
}

.metric-card {
    background: rgba(11, 18, 29, 0.9);
    border: 1px solid rgba(90, 110, 140, 0.25);
    border-radius: 14px;
    padding: 14px;
    min-height: 92px;
}

.metric-label {
    color: #7f8da3;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}

.metric-value {
    color: #eef4ff;
    font-size: 25px;
    font-weight: 800;
    margin-top: 4px;
}

.reward-card {
    background:
        linear-gradient(
            135deg,
            rgba(0, 229, 168, 0.12),
            rgba(10, 20, 32, 0.95)
        );
    border: 1px solid rgba(0, 229, 168, 0.30);
    border-radius: 16px;
    padding: 18px;
}

.penalty-card {
    background:
        linear-gradient(
            135deg,
            rgba(255, 75, 75, 0.12),
            rgba(20, 13, 18, 0.95)
        );
    border: 1px solid rgba(255, 75, 75, 0.28);
    border-radius: 16px;
    padding: 18px;
}

.event-box {
    background: rgba(11, 17, 27, 0.85);
    border: 1px solid rgba(100, 120, 150, 0.18);
    border-radius: 10px;
    padding: 9px 12px;
    margin-bottom: 6px;
    font-size: 12px;
}

.route-box {
    background: rgba(10, 22, 19, 0.90);
    border: 1px solid rgba(0, 229, 168, 0.22);
    border-radius: 14px;
    padding: 14px;
    line-height: 2;
}

.section-title {
    font-size: 18px;
    font-weight: 800;
    margin-top: 10px;
}

.small-muted {
    color: #77859b;
    font-size: 12px;
}

</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# DATA MODEL
# ============================================================

@dataclass
class Trajectory:
    algorithm: str

    success: bool

    route: List[int] = field(default_factory=list)

    route_names: List[str] = field(default_factory=list)

    soc_at_node: List[float] = field(default_factory=list)

    charging_nodes: Set[int] = field(default_factory=set)

    total_distance: float = 0.0

    total_time: float = 0.0

    energy_consumed: float = 0.0

    charging_cost: float = 0.0

    total_reward: float = 0.0

    total_penalty: float = 0.0

    step_log: List[Dict[str, Any]] = field(default_factory=list)

    reward_breakdown: Dict[str, float] = field(default_factory=dict)

    failure_reason: str = ""

    model_path: str = ""

    model_loaded: bool = False

    training_mode: bool = False


# ============================================================
# CONFIG LOADER
# ============================================================

def load_config():

    config_path = os.path.join(
        PROJECT_ROOT,
        "config.yaml"
    )

    if not os.path.exists(config_path):

        st.error(
            "❌ config.yaml not found in project root:\n"
            + PROJECT_ROOT
        )

        st.stop()

    import yaml

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = load_config()


# ============================================================
# GRAPH
# ============================================================

GRAPH = build_road_network(
    seed=CFG["network"]["seed"]
)


# ============================================================
# MODEL DIRECTORIES
# ============================================================

MODEL_DIRECTORIES = [
    os.path.join(PROJECT_ROOT, "models"),
    os.path.join(PROJECT_ROOT, "trained_models"),
    os.path.join(PROJECT_ROOT, "model"),
    os.path.join(PROJECT_ROOT, "checkpoints"),
]


# ============================================================
# FIND MODEL
# ============================================================

def find_model(algorithm: str):

    name = algorithm.lower()

    candidates = []

    for directory in MODEL_DIRECTORIES:

        candidates.extend(
            [
                os.path.join(
                    directory,
                    f"{name}_ev_model.zip"
                ),
                os.path.join(
                    directory,
                    f"{name}_model.zip"
                ),
                os.path.join(
                    directory,
                    f"{name}.zip"
                ),
                os.path.join(
                    directory,
                    "best_model.zip"
                ),
            ]
        )

    # Existing paths only
    for path in candidates:

        if os.path.isfile(path):
            return path

    return None


# ============================================================
# SAFE FLOAT
# ============================================================

def safe_float(value, default=0.0):

    try:
        return float(value)

    except Exception:
        return default


# ============================================================
# GRAPH METRICS
# ============================================================

def calculate_route_metrics(route):

    total_distance = 0.0
    total_time = 0.0
    total_energy = 0.0

    if len(route) < 2:
        return 0.0, 0.0, 0.0

    for a, b in zip(route[:-1], route[1:]):

        try:
            edge = GRAPH.edges[a, b]

        except Exception:
            continue

        total_distance += safe_float(
            edge.get("distance_km", 0)
        )

        total_time += safe_float(
            edge.get("travel_time_min", 0)
        )

        total_energy += safe_float(
            edge.get("energy_consumption", 0)
        )

    return (
        round(total_distance, 2),
        round(total_time, 2),
        round(total_energy, 3),
    )


# ============================================================
# SOC CALCULATION FOR BASELINES
# ============================================================

def calculate_soc_history(
    route,
    initial_soc
):

    battery_capacity = safe_float(
        CFG["environment"].get(
            "battery_capacity_kwh",
            60.0
        ),
        60.0,
    )

    soc = float(initial_soc)

    history = [soc]

    for a, b in zip(route[:-1], route[1:]):

        try:
            edge = GRAPH.edges[a, b]

            energy = safe_float(
                edge.get(
                    "energy_consumption",
                    0
                )
            )

            soc -= energy / battery_capacity

            soc = max(
                0.0,
                min(1.0, soc)
            )

            history.append(soc)

        except Exception:

            history.append(soc)

    return history


# ============================================================
# CHARGING COST
# ============================================================

def calculate_charging_cost(env):

    total = 0.0

    events = getattr(
        env,
        "charging_events",
        []
    )

    for event in events:

        if isinstance(event, dict):

            total += safe_float(
                event.get("cost", 0)
            )

        else:

            try:
                total += safe_float(
                    getattr(event, "cost", 0)
                )

            except Exception:
                pass

    return round(total, 2)


# ============================================================
# PPO / DQN MODEL LOADER
# ============================================================

def load_rl_model(
    algorithm,
    model_path
):

    try:

        from stable_baselines3 import PPO, DQN

    except Exception as e:

        raise RuntimeError(
            "Stable-Baselines3 is not installed.\n\n"
            "Run:\n"
            ".\\.venv\\Scripts\\python.exe "
            "-m pip install stable-baselines3\n\n"
            f"Original error: {e}"
        )

    if algorithm == "PPO":

        return PPO.load(
            model_path,
            device="cpu"
        )

    if algorithm == "DQN":

        return DQN.load(
            model_path,
            device="cpu"
        )

    raise ValueError(
        f"Unsupported RL algorithm: {algorithm}"
    )


# ============================================================
# TRAIN MODEL
# ============================================================

def train_rl_model(
    algorithm,
    total_timesteps,
    start_node,
    destination_node,
    initial_soc,
):

    try:

        from stable_baselines3 import PPO, DQN

    except Exception as e:

        raise RuntimeError(
            "Stable-Baselines3 missing.\n"
            "Install it first."
        ) from e

    os.makedirs(
        os.path.join(
            PROJECT_ROOT,
            "models"
        ),
        exist_ok=True,
    )

    def make_env():

        return EVRoutingEnv(
            config_path=os.path.join(
                PROJECT_ROOT,
                "config.yaml"
            ),
            start_node=start_node,
            destination_node=destination_node,
            initial_soc=initial_soc,
        )

    env = make_env()

    # --------------------------------------------------------
    # PPO
    # --------------------------------------------------------

    if algorithm == "PPO":

        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=256,
            batch_size=64,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            verbose=1,
            device="cpu",
        )

    # --------------------------------------------------------
    # DQN
    # --------------------------------------------------------

    elif algorithm == "DQN":

        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=1e-4,
            buffer_size=10000,
            learning_starts=500,
            batch_size=64,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            exploration_fraction=0.25,
            exploration_final_eps=0.05,
            verbose=1,
            device="cpu",
        )

    else:

        raise ValueError(
            "Only PPO and DQN can be trained."
        )

    model.learn(
        total_timesteps=int(total_timesteps),
        progress_bar=False,
    )

    path = os.path.join(
        PROJECT_ROOT,
        "models",
        f"{algorithm.lower()}_ev_model.zip"
    )

    model.save(path)

    try:
        env.close()
    except Exception:
        pass

    return path


# ============================================================
# RL TRAJECTORY
# ============================================================

def run_rl_episode(
    algorithm,
    start_node,
    destination_node,
    initial_soc,
):

    model_path = find_model(
        algorithm
    )

    if model_path is None:

        return Trajectory(
            algorithm=algorithm,
            success=False,
            route=[start_node],
            route_names=[
                node_name(start_node)
            ],
            soc_at_node=[initial_soc],
            failure_reason=(
                f"No trained {algorithm} model found.\n\n"
                f"Expected something like:\n"
                f"models/{algorithm.lower()}_ev_model.zip\n\n"
                f"Use the 'Train {algorithm}' button "
                f"in the sidebar."
            ),
            model_loaded=False,
            model_path="",
        )

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    model = load_rl_model(
        algorithm,
        model_path
    )

    # --------------------------------------------------------
    # CREATE ENVIRONMENT
    # --------------------------------------------------------

    env = EVRoutingEnv(
        config_path=os.path.join(
            PROJECT_ROOT,
            "config.yaml"
        ),
        start_node=start_node,
        destination_node=destination_node,
        initial_soc=initial_soc,
        seed=CFG["network"].get(
            "seed",
            42
        ),
    )

    # --------------------------------------------------------
    # RESET
    # --------------------------------------------------------

    obs, info = env.reset(
        options={
            "start_node": start_node,
            "destination_node": destination_node,
            "initial_soc": initial_soc,
        }
    )

    done = False

    total_reward = 0.0
    total_penalty = 0.0

    step_log = []

    soc_history = [
        float(initial_soc)
    ]

    charging_nodes = set()

    # --------------------------------------------------------
    # RL LOOP
    # --------------------------------------------------------

    max_loop = int(
        CFG["environment"].get(
            "max_steps_per_episode",
            100
        )
    ) + 10

    loop_count = 0

    while not done and loop_count < max_loop:

        loop_count += 1

        # ----------------------------------------------
        # PPO / DQN ACTION
        # ----------------------------------------------

        action, _state = model.predict(
            obs,
            deterministic=True
        )

        try:

            action_int = int(action)

        except Exception:

            action_int = int(
                action.item()
            )

        # ----------------------------------------------
        # ENVIRONMENT STEP
        # ----------------------------------------------

        obs, reward, terminated, truncated, info = env.step(
            action_int
        )

        done = bool(
            terminated or truncated
        )

        reward = safe_float(
            reward
        )

        penalty = safe_float(
            info.get(
                "penalty",
                0
            )
        )

        total_reward += reward

        total_penalty += penalty

        # ----------------------------------------------
        # SOC
        # ----------------------------------------------

        current_soc = safe_float(
            info.get(
                "battery_soc",
                getattr(
                    env,
                    "soc",
                    initial_soc
                ),
            ),
            initial_soc,
        )

        soc_history.append(
            current_soc
        )

        # ----------------------------------------------
        # CHARGING
        # ----------------------------------------------

        action_reason = str(
            info.get(
                "action_reason",
                ""
            )
        )

        if (
            "Charged" in action_reason
            or "charg" in action_reason.lower()
        ):

            charging_nodes.add(
                getattr(
                    env,
                    "current_node",
                    start_node
                )
            )

        # ----------------------------------------------
        # STEP LOG
        # ----------------------------------------------

        breakdown = info.get(
            "reward_breakdown",
            {}
        )

        if not isinstance(
            breakdown,
            dict
        ):
            breakdown = {}

        row = {
            "Step": info.get(
                "step",
                loop_count
            ),
            "Node": info.get(
                "current_node_name",
                node_name(
                    getattr(
                        env,
                        "current_node",
                        start_node
                    )
                ),
            ),
            "SOC (%)": round(
                current_soc * 100,
                2
            ),
            "Action": action_int,
            "Reward": round(
                reward,
                3
            ),
            "Penalty": round(
                penalty,
                3
            ),
            "Penalty Reason": info.get(
                "penalty_reason",
                ""
            ),
            "Action Reason": action_reason,
        }

        # Add every reward component
        for key, value in breakdown.items():

            row[
                f"Reward: {key}"
            ] = round(
                safe_float(value),
                3
            )

        step_log.append(
            row
        )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    route = list(
        getattr(
            env,
            "route_taken",
            [start_node]
        )
    )

    total_distance, total_time, total_energy = (
        calculate_route_metrics(route)
    )

    charging_cost = calculate_charging_cost(
        env
    )

    success = (
        getattr(
            env,
            "current_node",
            None
        )
        == destination_node
    )

    failure_reason = ""

    if not success:

        if loop_count >= max_loop:

            failure_reason = (
                "Maximum episode steps reached."
            )

        else:

            failure_reason = (
                "Destination was not reached."
            )

    # --------------------------------------------------------
    # CLOSE
    # --------------------------------------------------------

    try:
        env.close()
    except Exception:
        pass

    # --------------------------------------------------------
    # FINAL BREAKDOWN
    # --------------------------------------------------------

    breakdown_totals = {}

    for row in step_log:

        for key, value in row.items():

            if key.startswith(
                "Reward: "
            ):

                name = key.replace(
                    "Reward: ",
                    ""
                )

                breakdown_totals[name] = (
                    breakdown_totals.get(
                        name,
                        0.0
                    )
                    + safe_float(value)
                )

    return Trajectory(
        algorithm=algorithm,
        success=success,
        route=route,
        route_names=[
            node_name(n)
            for n in route
        ],
        soc_at_node=soc_history,
        charging_nodes=charging_nodes,
        total_distance=total_distance,
        total_time=total_time,
        energy_consumed=total_energy,
        charging_cost=charging_cost,
        total_reward=round(
            total_reward,
            3
        ),
        total_penalty=round(
            total_penalty,
            3
        ),
        step_log=step_log,
        reward_breakdown=breakdown_totals,
        failure_reason=failure_reason,
        model_path=model_path,
        model_loaded=True,
    )


# ============================================================
# BASELINE TRAJECTORY
# ============================================================

def run_baseline(
    algorithm,
    start_node,
    destination_node,
    initial_soc,
):

    fn = None

    if algorithm == "ShortestPath":

        fn = run_shortest_path_episode

    elif algorithm == "NearestCharger":

        fn = run_nearest_charger_episode

    elif algorithm == "RuleBased":

        fn = run_rule_based_episode

    if fn is None:

        return Trajectory(
            algorithm=algorithm,
            success=False,
            route=[start_node],
            route_names=[
                node_name(start_node)
            ],
            soc_at_node=[initial_soc],
            failure_reason=(
                f"{algorithm} import is unavailable.\n\n"
                f"Import error:\n"
                f"{BASELINE_IMPORT_ERRORS.get(algorithm, 'unknown')}"
            ),
        )

    graph = build_road_network(
        seed=CFG["network"]["seed"]
    )

    try:

        result = fn(
            graph,
            CFG,
            start_node,
            destination_node,
            initial_soc,
        )

    except Exception as e:

        return Trajectory(
            algorithm=algorithm,
            success=False,
            route=[start_node],
            route_names=[
                node_name(start_node)
            ],
            soc_at_node=[initial_soc],
            failure_reason=(
                f"{algorithm} failed:\n\n"
                f"{type(e).__name__}: {e}"
            ),
        )

    route = result.get(
        "route",
        [start_node]
    )

    soc_history = calculate_soc_history(
        route,
        initial_soc
    )

    return Trajectory(
        algorithm=result.get(
            "algorithm",
            algorithm
        ),
        success=bool(
            result.get(
                "success",
                False
            )
        ),
        route=route,
        route_names=result.get(
            "route_names",
            [
                node_name(n)
                for n in route
            ]
        ),
        soc_at_node=soc_history,
        charging_nodes=set(),
        total_distance=safe_float(
            result.get(
                "total_distance",
                0
            )
        ),
        total_time=safe_float(
            result.get(
                "total_time",
                0
            )
        ),
        energy_consumed=safe_float(
            result.get(
                "energy_consumed",
                0
            )
        ),
        charging_cost=safe_float(
            result.get(
                "charging_cost",
                0
            )
        ),
        failure_reason=result.get(
            "failure_reason",
            ""
        ),
    )


# ============================================================
# MAIN DISPATCH
# ============================================================

def get_trajectory(
    algorithm,
    start_node,
    destination_node,
    initial_soc,
):

    if algorithm in (
        "PPO",
        "DQN"
    ):

        return run_rl_episode(
            algorithm,
            start_node,
            destination_node,
            initial_soc,
        )

    return run_baseline(
        algorithm,
        start_node,
        destination_node,
        initial_soc,
    )


# ============================================================
# CITY MAP
# ============================================================

ROAD_COLOR = "#343947"
ROAD_EDGE_COLOR = "#555c6e"
CENTERLINE_COLOR = "#f4d35e"


def base_city_figure():

    fig = go.Figure()

    drawn_pairs = set()

    for u, v in GRAPH.edges():

        pair = tuple(
            sorted(
                (u, v)
            )
        )

        if pair in drawn_pairs:
            continue

        drawn_pairs.add(pair)

        curve = edge_curve(
            u,
            v,
            n_points=30
        )

        # Outer road
        fig.add_trace(
            go.Scatter(
                x=curve[:, 0],
                y=curve[:, 1],
                mode="lines",
                line=dict(
                    color=ROAD_EDGE_COLOR,
                    width=15
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )

        # Inner road
        fig.add_trace(
            go.Scatter(
                x=curve[:, 0],
                y=curve[:, 1],
                mode="lines",
                line=dict(
                    color=ROAD_COLOR,
                    width=10
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )

        # Road center
        fig.add_trace(
            go.Scatter(
                x=curve[:, 0],
                y=curve[:, 1],
                mode="lines",
                line=dict(
                    color=CENTERLINE_COLOR,
                    width=1.5,
                    dash="dash"
                ),
                opacity=0.75,
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Nodes
    for node_id, position in NODE_POSITIONS.items():

        x, y = position

        is_charger = (
            node_id in CHARGING_STATIONS
        )

        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers+text",
                marker=dict(
                    size=28 if is_charger else 18,
                    color=(
                        "#00E5A8"
                        if is_charger
                        else "#8993a7"
                    ),
                    symbol=(
                        "hexagon"
                        if is_charger
                        else "circle"
                    ),
                    line=dict(
                        color="white",
                        width=1.5
                    ),
                ),
                text=[
                    "⚡"
                    if is_charger
                    else ""
                ],
                textposition="middle center",
                hovertext=(
                    node_name(node_id)
                    + (
                        " — Charging Station"
                        if is_charger
                        else ""
                    )
                ),
                hoverinfo="text",
                showlegend=False,
            )
        )

        fig.add_annotation(
            x=x,
            y=y - 0.35,
            text=node_name(node_id),
            showarrow=False,
            font=dict(
                size=10,
                color="#d7dae0"
            ),
        )

    fig.update_layout(
        plot_bgcolor="#11141b",
        paper_bgcolor="#11141b",
        xaxis=dict(
            visible=False,
            range=[-1.5, 10.5]
        ),
        yaxis=dict(
            visible=False,
            range=[-3.5, 9.5],
            scaleanchor="x",
            scaleratio=1
        ),
        margin=dict(
            l=5,
            r=5,
            t=5,
            b=5
        ),
        height=590,
        showlegend=False,
    )

    return fig


# ============================================================
# ROUTE HIGHLIGHT
# ============================================================

def add_route_highlight(
    fig,
    route,
    color="#00E5A8"
):

    for u, v in zip(
        route[:-1],
        route[1:]
    ):

        try:

            curve = edge_curve(
                u,
                v,
                n_points=30
            )

            fig.add_trace(
                go.Scatter(
                    x=curve[:, 0],
                    y=curve[:, 1],
                    mode="lines",
                    line=dict(
                        color=color,
                        width=5
                    ),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        except Exception:
            pass


# ============================================================
# START / DESTINATION
# ============================================================

def add_start_dest_markers(
    fig,
    start_node,
    dest_node
):

    sx, sy = NODE_POSITIONS[
        start_node
    ]

    dx, dy = NODE_POSITIONS[
        dest_node
    ]

    fig.add_trace(
        go.Scatter(
            x=[sx],
            y=[sy],
            mode="markers",
            marker=dict(
                size=38,
                color="rgba(0,229,168,0.25)",
                symbol="circle"
            ),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[dx],
            y=[dy],
            mode="markers",
            marker=dict(
                size=38,
                color="rgba(255,80,80,0.25)",
                symbol="circle"
            ),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    fig.add_annotation(
        x=sx,
        y=sy + 0.55,
        text="🚩 START",
        showarrow=False,
        font=dict(
            size=11,
            color="#00E5A8"
        )
    )

    fig.add_annotation(
        x=dx,
        y=dy + 0.55,
        text="🏁 DESTINATION",
        showarrow=False,
        font=dict(
            size=11,
            color="#ff5050"
        )
    )


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
<div class="hero">

<div class="hero-title">
⚡ Smart EV-RL
</div>

<div class="hero-subtitle">
Reinforcement-learning based EV route, battery and charging
optimization — Bengaluru city simulation
</div>

<br>

<span class="rl-badge">🧠 REINFORCEMENT LEARNING</span>
<span class="rl-badge">PPO</span>
<span class="rl-badge">DQN</span>
<span class="rl-badge">REWARD ENGINE</span>
<span class="rl-badge">PENALTY ENGINE</span>
<span class="rl-badge">EV SIMULATION</span>

</div>
""",
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("🚗 Trip Setup")

    node_options = {
        node_name(i): i
        for i in range(
            len(NODE_NAMES)
        )
    }

    node_values = list(
        node_options.values()
    )

    default_start = CFG["network"].get(
        "start_node",
        node_values[0]
    )

    default_dest = CFG["network"].get(
        "destination_node",
        node_values[-1]
    )

    if default_start not in node_values:
        default_start = node_values[0]

    if default_dest not in node_values:
        default_dest = node_values[-1]

    start_name = st.selectbox(
        "Start",
        list(node_options.keys()),
        index=node_values.index(
            default_start
        ),
    )

    destination_name = st.selectbox(
        "Destination",
        list(node_options.keys()),
        index=node_values.index(
            default_dest
        ),
    )

    initial_soc = st.slider(
        "Initial Battery SOC",
        0.05,
        1.00,
        float(
            CFG["environment"].get(
                "initial_soc",
                0.70
            )
        ),
        0.05,
    )

    algorithm = st.selectbox(
        "Algorithm",
        [
            "PPO",
            "DQN",
            "ShortestPath",
            "NearestCharger",
            "RuleBased",
        ],
        index=0,
    )

    speed = st.select_slider(
        "Playback Speed",
        options=[
            "0.5x",
            "1x",
            "2x",
            "5x"
        ],
        value="1x",
    )

    st.divider()

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    st.subheader("🧠 RL Training")

    if algorithm in (
        "PPO",
        "DQN"
    ):

        timesteps = st.select_slider(
            "Training Timesteps",
            options=[
                1000,
                3000,
                5000,
                10000,
                20000,
            ],
            value=3000,
        )

        existing_model = find_model(
            algorithm
        )

        if existing_model:

            st.success(
                f"Model found:\n"
                f"{existing_model}"
            )

        else:

            st.warning(
                f"No trained {algorithm} model found."
            )

        train_button = st.button(
            f"🔥 Train {algorithm}",
            use_container_width=True,
        )

        if train_button:

            with st.spinner(
                f"Training {algorithm} for "
                f"{timesteps} timesteps..."
            ):

                try:

                    model_path = train_rl_model(
                        algorithm,
                        timesteps,
                        node_options[start_name],
                        node_options[destination_name],
                        initial_soc,
                    )

                    st.success(
                        f"✅ {algorithm} training completed!"
                    )

                    st.code(
                        model_path
                    )

                    st.session_state[
                        "last_model"
                    ] = model_path

                except Exception:

                    st.error(
                        f"❌ {algorithm} training failed."
                    )

                    st.code(
                        traceback.format_exc()
                    )

    st.divider()

    calculate_button = st.button(
        "🧭 Calculate & Animate Route",
        use_container_width=True,
        type="primary",
    )

    st.caption(
        "PPO/DQN use the real Gymnasium EV environment "
        "and reward function."
    )


# ============================================================
# SESSION STATE
# ============================================================

if "trajectory" not in st.session_state:

    st.session_state.trajectory = None


# ============================================================
# SPEED
# ============================================================

speed_map = {
    "0.5x": 0.06,
    "1x": 0.03,
    "2x": 0.015,
    "5x": 0.006,
}

frame_delay = speed_map[
    speed
]


# ============================================================
# SELECTED NODES
# ============================================================

start_node = node_options[
    start_name
]

destination_node = node_options[
    destination_name
]


# ============================================================
# CALCULATE
# ============================================================

if calculate_button:

    if start_node == destination_node:

        st.error(
            "Start and destination must be different."
        )

        st.stop()

    with st.spinner(
        f"Running {algorithm}..."
    ):

        try:

            st.session_state.trajectory = (
                get_trajectory(
                    algorithm,
                    start_node,
                    destination_node,
                    initial_soc,
                )
            )

        except Exception:

            st.session_state.trajectory = None

            st.error(
                "❌ Route execution failed."
            )

            st.code(
                traceback.format_exc()
            )


# ============================================================
# CURRENT TRAJECTORY
# ============================================================

traj = st.session_state.trajectory


# ============================================================
# MAIN LAYOUT
# ============================================================

col_map, col_status = st.columns(
    [2.25, 1]
)


# ============================================================
# MAP
# ============================================================

with col_map:

    map_placeholder = st.empty()

    if traj is None:

        fig = base_city_figure()

        add_start_dest_markers(
            fig,
            start_node,
            destination_node
        )

        map_placeholder.plotly_chart(
            fig,
            use_container_width=True,
        )

    else:

        fig = base_city_figure()

        add_start_dest_markers(
            fig,
            start_node,
            destination_node
        )

        route_color = (
            "#00E5A8"
            if traj.success
            else "#ff5050"
        )

        add_route_highlight(
            fig,
            traj.route,
            route_color
        )

        map_placeholder.plotly_chart(
            fig,
            use_container_width=True,
        )

        if traj.success:

            play_button = st.button(
                "▶️ Play EV Animation",
                use_container_width=True,
            )

            if play_button:

                try:

                    positions, headings, node_idx = (
                        build_route_trajectory(
                            traj.route,
                            points_per_edge=20
                        )
                    )

                    for i in range(
                        0,
                        len(positions),
                        2
                    ):

                        frame_fig = go.Figure(
                            fig.data
                        )

                        frame_fig.update_layout(
                            fig.layout
                        )

                        for trace in car_traces(
                            positions[i][0],
                            positions[i][1],
                            headings[i],
                        ):

                            frame_fig.add_trace(
                                trace
                            )

                        map_placeholder.plotly_chart(
                            frame_fig,
                            use_container_width=True,
                            key=f"frame_{i}",
                        )

                        time.sleep(
                            frame_delay
                        )

                except Exception:

                    st.warning(
                        "Animation unavailable, "
                        "but route calculation succeeded."
                    )

        else:

            st.error(
                f"❌ {traj.algorithm} did not reach destination."
            )

            if traj.failure_reason:

                st.warning(
                    traj.failure_reason
                )


# ============================================================
# STATUS PANEL
# ============================================================

with col_status:

    st.subheader("⚡ EV Status")

    if traj is None:

        st.info(
            "Select a trip and click "
            "**Calculate & Animate Route**."
        )

    else:

        # ----------------------------------------------------
        # MODEL STATUS
        # ----------------------------------------------------

        if traj.algorithm in (
            "PPO",
            "DQN"
        ):

            if traj.model_loaded:

                st.success(
                    f"🧠 Real {traj.algorithm} model loaded"
                )

            else:

                st.warning(
                    f"⚠️ {traj.algorithm} model not loaded"
                )

        # ----------------------------------------------------
        # BASIC METRICS
        # ----------------------------------------------------

        a, b = st.columns(2)

        a.metric(
            "Algorithm",
            traj.algorithm
        )

        b.metric(
            "Success",
            "✅ YES"
            if traj.success
            else "❌ NO"
        )

        a.metric(
            "Distance",
            f"{traj.total_distance:.2f} km"
        )

        b.metric(
            "Travel Time",
            f"{traj.total_time:.1f} min"
        )

        a.metric(
            "Energy Used",
            f"{traj.energy_consumed:.2f} kWh"
        )

        b.metric(
            "Charging Cost",
            f"₹{traj.charging_cost:.2f}"
        )

        final_soc = (
            traj.soc_at_node[-1]
            if traj.soc_at_node
            else initial_soc
        )

        a.metric(
            "Final SOC",
            f"{final_soc * 100:.1f}%"
        )

        b.metric(
            "Charging Stops",
            str(
                len(
                    traj.charging_nodes
                )
            )
        )

        # ----------------------------------------------------
        # RL METRICS
        # ----------------------------------------------------

        if traj.algorithm in (
            "PPO",
            "DQN"
        ):

            st.divider()

            st.markdown(
                "### 🧠 RL PERFORMANCE"
            )

            a, b = st.columns(2)

            a.metric(
                "TOTAL REWARD",
                f"{traj.total_reward:.2f}"
            )

            b.metric(
                "TOTAL PENALTY",
                f"{traj.total_penalty:.2f}"
            )

            # Net reward
            net_reward = (
                traj.total_reward
                + traj.total_penalty
            )

            a.metric(
                "NET RL SCORE",
                f"{net_reward:.2f}"
            )

            avg_reward = (
                traj.total_reward
                / max(
                    1,
                    len(
                        traj.step_log
                    )
                )
            )

            b.metric(
                "AVG STEP REWARD",
                f"{avg_reward:.2f}"
            )


# ============================================================
# ROUTE
# ============================================================

if traj is not None:

    st.divider()

    st.markdown(
        "### 🛣️ ROUTE"
    )

    st.markdown(
        f"""
<div class="route-box">

<b>{' → '.join(traj.route_names)}</b>

</div>
""",
        unsafe_allow_html=True
    )


# ============================================================
# RL REWARD / PENALTY SECTION
# ============================================================

if (
    traj is not None
    and traj.algorithm in (
        "PPO",
        "DQN"
    )
    and traj.step_log
):

    st.divider()

    st.markdown(
        "## 🧠 Reinforcement Learning Analysis"
    )

    st.caption(
        "Observation → Agent → Action → "
        "Environment → Reward/Penalty → Next State"
    )

    # --------------------------------------------------------
    # REWARD / PENALTY CARDS
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "🎯 Total Reward",
        f"{traj.total_reward:.2f}"
    )

    c2.metric(
        "⚠️ Total Penalty",
        f"{traj.total_penalty:.2f}"
    )

    c3.metric(
        "📈 Net Reward",
        f"{traj.total_reward + traj.total_penalty:.2f}"
    )

    c4.metric(
        "🔢 RL Steps",
        str(
            len(
                traj.step_log
            )
        )
    )

    # --------------------------------------------------------
    # STEP DATAFRAME
    # --------------------------------------------------------

    df_steps = pd.DataFrame(
        traj.step_log
    )

    # --------------------------------------------------------
    # CHART 1 — REWARD
    # --------------------------------------------------------

    st.markdown(
        "### 📈 Reward vs Step"
    )

    reward_cols = [
        "Step",
        "Reward",
    ]

    if all(
        c in df_steps.columns
        for c in reward_cols
    ):

        reward_chart = df_steps[
            reward_cols
        ].copy()

        reward_chart = (
            reward_chart
            .set_index("Step")
        )

        st.line_chart(
            reward_chart,
            height=280,
        )

    # --------------------------------------------------------
    # CHART 2 — PENALTY
    # --------------------------------------------------------

    st.markdown(
        "### ⚠️ Penalty vs Step"
    )

    if (
        "Step" in df_steps.columns
        and "Penalty" in df_steps.columns
    ):

        penalty_chart = df_steps[
            [
                "Step",
                "Penalty"
            ]
        ].copy()

        penalty_chart = (
            penalty_chart
            .set_index("Step")
        )

        st.bar_chart(
            penalty_chart,
            height=250,
        )

    # --------------------------------------------------------
    # CHART 3 — CUMULATIVE REWARD
    # --------------------------------------------------------

    st.markdown(
        "### 🚀 Cumulative Reward"
    )

    if (
        "Reward" in df_steps.columns
    ):

        cumulative_df = pd.DataFrame()

        cumulative_df["Step"] = (
            df_steps["Step"]
        )

        cumulative_df[
            "Cumulative Reward"
        ] = (
            df_steps["Reward"]
            .cumsum()
        )

        cumulative_df = (
            cumulative_df
            .set_index("Step")
        )

        st.line_chart(
            cumulative_df,
            height=280,
        )

    # --------------------------------------------------------
    # CHART 4 — SOC
    # --------------------------------------------------------

    st.markdown(
        "### 🔋 Battery SOC"
    )

    if (
        "Step" in df_steps.columns
        and "SOC (%)" in df_steps.columns
    ):

        soc_df = df_steps[
            [
                "Step",
                "SOC (%)"
            ]
        ].copy()

        soc_df = (
            soc_df
            .set_index("Step")
        )

        st.line_chart(
            soc_df,
            height=280,
        )


# ============================================================
# REWARD BREAKDOWN
# ============================================================

if (
    traj is not None
    and traj.reward_breakdown
):

    st.divider()

    st.markdown(
        "## 🎯 Reward Breakdown"
    )

    breakdown_data = []

    for key, value in sorted(
        traj.reward_breakdown.items()
    ):

        breakdown_data.append(
            {
                "Reward Component": key,
                "Total Contribution": round(
                    value,
                    3
                ),
            }
        )

    breakdown_df = pd.DataFrame(
        breakdown_data
    )

    st.dataframe(
        breakdown_df,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# STEP LOG
# ============================================================

if (
    traj is not None
    and traj.step_log
):

    st.divider()

    st.markdown(
        "## 📡 RL Step-by-Step Event Log"
    )

    st.caption(
        "Every environment interaction is recorded."
    )

    df_log = pd.DataFrame(
        traj.step_log
    )

    preferred_columns = [
        "Step",
        "Node",
        "SOC (%)",
        "Action",
        "Reward",
        "Penalty",
        "Penalty Reason",
        "Action Reason",
    ]

    visible_columns = [
        c
        for c in preferred_columns
        if c in df_log.columns
    ]

    st.dataframe(
        df_log[
            visible_columns
        ],
        use_container_width=True,
        hide_index=True,
    )

    # Full data
    with st.expander(
        "🔎 Show complete reward breakdown per step"
    ):

        st.dataframe(
            df_log,
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# PENALTY EXPLANATION
# ============================================================

if (
    traj is not None
    and traj.step_log
):

    penalty_rows = []

    for row in traj.step_log:

        penalty = safe_float(
            row.get(
                "Penalty",
                0
            )
        )

        if penalty < 0:

            penalty_rows.append(
                {
                    "Step": row.get(
                        "Step",
                        ""
                    ),
                    "Node": row.get(
                        "Node",
                        ""
                    ),
                    "Penalty": penalty,
                    "Reason": row.get(
                        "Penalty Reason",
                        ""
                    ),
                }
            )

    if penalty_rows:

        st.divider()

        st.markdown(
            "## ⚠️ Why Did the Agent Get Penalized?"
        )

        penalty_df = pd.DataFrame(
            penalty_rows
        )

        st.dataframe(
            penalty_df,
            use_container_width=True,
            hide_index=True,
        )

    else:

        if traj.algorithm in (
            "PPO",
            "DQN"
        ):

            st.success(
                "🎉 No negative penalty events "
                "were recorded in this episode."
            )


# ============================================================
# CHARGING EVENTS
# ============================================================

if (
    traj is not None
    and traj.charging_nodes
):

    st.divider()

    st.markdown(
        "## ⚡ Charging Decisions"
    )

    charging_names = [
        node_name(n)
        for n in sorted(
            traj.charging_nodes
        )
    ]

    for name in charging_names:

        st.success(
            f"⚡ Charging decision at {name}"
        )


# ============================================================
# ALGORITHM COMPARISON
# ============================================================

st.divider()

st.markdown(
    "## 📊 Algorithm Comparison"
)

eval_csv = os.path.join(
    PROJECT_ROOT,
    "results",
    "evaluation_results.csv"
)

if os.path.exists(
    eval_csv
):

    try:

        evaluation_df = pd.read_csv(
            eval_csv
        )

        st.dataframe(
            evaluation_df,
            use_container_width=True,
            hide_index=True,
        )

    except Exception as e:

        st.warning(
            f"Could not load evaluation results: {e}"
        )

else:

    comparison_cols = st.columns(5)

    comparison_algorithms = [
        "PPO",
        "DQN",
        "ShortestPath",
        "NearestCharger",
        "RuleBased",
    ]

    for col, name in zip(
        comparison_cols,
        comparison_algorithms
    ):

        with col:

            st.markdown(
                f"**{name}**"
            )

            if name in (
                "PPO",
                "DQN"
            ):

                model = find_model(
                    name
                )

                if model:

                    st.success(
                        "Model available"
                    )

                else:

                    st.warning(
                        "Not trained"
                    )

            else:

                st.info(
                    "Baseline"
                )


# ============================================================
# PROJECT ARCHITECTURE
# ============================================================

st.divider()

with st.expander(
    "🧠 PROJECT ARCHITECTURE — HOW THIS IS ACTUALLY RL"
):

    st.markdown