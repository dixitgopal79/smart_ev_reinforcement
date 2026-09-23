"""
environment/ev_env.py

Custom Gymnasium environment: the EV physically moves node-by-node through
a NetworkX road graph (16 named Bengaluru-style localities) and must decide
when/whether to charge. No shortest path is computed for the agent -- it
must learn the route itself through trial and error against the reward
function in reward.py.

ACTION SPACE (Discrete(MAX_NEIGHBORS + 1) = Discrete(5)):
    0..3 -> move to the k-th outgoing neighbor of the CURRENT node, where
            neighbors are sorted by node id ascending. If the current node
            has fewer than 4 outgoing edges, the unused slot indices are
            INVALID actions (penalized, EV stays in place).
    4    -> CHARGE. Only valid if the current node is a charging station.
            Charges for one step at min(max_charging_power, needed) kW.

OBSERVATION SPACE: see environment/state.py::OBS_FIELD_NAMES for the full
18-value layout. Construction is delegated to state.build_observation() so
it can be unit-tested and reused by the dashboard's explainability panel.

Charging physics are delegated to charging.simulate_charge_step() so the
RL agent and the non-RL baselines all charge under identical rules --
required for a fair PPO/DQN vs. Shortest-Path/Rule-Based comparison.
"""

import yaml
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from environment.road_network import (
    build_road_network,
    get_charging_stations,
    shortest_path_distance,
    node_name,
)
from environment.reward import StepEvent, compute_reward, battery_risk_penalty
from environment.charging import simulate_charge_step
from environment.state import build_observation

MAX_NEIGHBORS = 4
CHARGE_ACTION = MAX_NEIGHBORS  # action index 4


def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


class EVRoutingEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, config_path="config.yaml", start_node=None, destination_node=None,
                 initial_soc=None, seed=None):
        super().__init__()

        self.cfg = load_config(config_path)
        self.env_cfg = self.cfg["environment"]
        self.reward_cfg = self.cfg["reward"]
        self.net_cfg = self.cfg.get("network", {})

        graph_seed = seed if seed is not None else self.net_cfg.get("seed", 42)
        self.graph = build_road_network(seed=graph_seed)
        self.num_nodes = self.graph.number_of_nodes()
        self.charging_stations = get_charging_stations(self.graph)

        self.start_node_default = (
            start_node if start_node is not None else self.net_cfg.get("start_node", 0)
        )
        self.destination_node_default = (
            destination_node if destination_node is not None
            else self.net_cfg.get("destination_node", self.num_nodes - 1)
        )
        self.initial_soc_default = (
            initial_soc if initial_soc is not None else self.env_cfg["initial_soc"]
        )

        self._graph_diameter_km = max(
            1.0, sum(d["distance_km"] for _, _, d in self.graph.edges(data=True)) / 4
        )
        self._max_price_seen = max(
            [d["price_per_kwh"] for _, d in self.graph.nodes(data=True) if d["is_charging_station"]]
            + [1.0]
        )

        self.action_space = spaces.Discrete(MAX_NEIGHBORS + 1)
        obs_dim = 8 + MAX_NEIGHBORS + MAX_NEIGHBORS + 2
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)

        self.max_steps = self.env_cfg["max_steps_per_episode"]
        self.battery_capacity = self.env_cfg["battery_capacity_kwh"]

        self.current_node = None
        self.destination_node = None
        self.soc = None
        self.steps_taken = 0
        self.visit_counts = {}
        self.step_log = []
        self.route_taken = []
        self.charging_events = []

    def _sorted_neighbors(self, node):
        return sorted(self.graph.successors(node))

    def _build_observation(self):
        return build_observation(self)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}

        self.current_node = options.get("start_node", self.start_node_default)
        self.destination_node = options.get("destination_node", self.destination_node_default)
        self.soc = float(options.get("initial_soc", self.initial_soc_default))
        self.steps_taken = 0
        self.visit_counts = {self.current_node: 1}
        self.step_log = []
        self.route_taken = [self.current_node]
        self.charging_events = []

        obs = self._build_observation()
        info = {"current_node": self.current_node, "destination_node": self.destination_node}
        return obs, info

    def step(self, action):
        self.steps_taken += 1
        terminated = False
        truncated = False
        neighbors = self._sorted_neighbors(self.current_node)

        prev_dist_to_dest = shortest_path_distance(self.graph, self.current_node, self.destination_node)
        if prev_dist_to_dest == float("inf"):
            prev_dist_to_dest = self._graph_diameter_km

        event = StepEvent(action_type="invalid")
        info = {"action_reason": "", "penalty_reason": ""}

        # ---------------- CHARGE ACTION ----------------
        if action == CHARGE_ACTION:
            node_data = self.graph.nodes[self.current_node]
            if node_data.get("is_charging_station") and node_data.get("available", True):
                result = simulate_charge_step(
                    soc=self.soc,
                    battery_capacity_kwh=self.battery_capacity,
                    max_charging_power_kw=self.env_cfg["max_charging_power"],
                    charging_efficiency=self.env_cfg["charging_efficiency"],
                    price_per_kwh=node_data["price_per_kwh"],
                    low_soc_threshold=self.env_cfg["low_soc_threshold"],
                )
                self.soc = result.soc_after
                event = StepEvent(
                    action_type="charge",
                    charging_cost=result.cost,
                    soc_before_charge=result.soc_before,
                    was_unnecessary_charge=result.was_unnecessary,
                    soc_after=self.soc,
                )
                info["action_reason"] = (
                    f"Charged {result.charge_kwh:.2f} kWh at {node_name(self.current_node)}"
                )
                self.charging_events.append(
                    {
                        "step": self.steps_taken,
                        "node": self.current_node,
                        "node_name": node_name(self.current_node),
                        "soc_before": round(result.soc_before, 4),
                        "soc_after": round(result.soc_after, 4),
                        "cost": round(result.cost, 2),
                    }
                )
            else:
                event = StepEvent(action_type="invalid")
                info["penalty_reason"] = "Charge action invalid: not at an available charging station"

        # ---------------- MOVE ACTION ----------------
        elif action < MAX_NEIGHBORS:
            if action < len(neighbors):
                next_node = neighbors[action]
                edge = self.graph.edges[self.current_node, next_node]
                energy_needed = edge["energy_consumption"]

                if energy_needed / self.battery_capacity > self.soc:
                    self.soc = 0.0
                    self.current_node = next_node
                    self.route_taken.append(next_node)
                    new_dist = shortest_path_distance(self.graph, self.current_node, self.destination_node)
                    if new_dist == float("inf"):
                        new_dist = self._graph_diameter_km
                    progress = prev_dist_to_dest - new_dist
                    event = StepEvent(
                        action_type="move",
                        edge_data=edge,
                        progress_km=progress,
                        battery_depleted=True,
                        soc_after=self.soc,
                    )
                    terminated = True
                    info["penalty_reason"] = "Battery depleted mid-route"
                else:
                    self.soc = self.soc - energy_needed / self.battery_capacity
                    self.current_node = next_node
                    self.route_taken.append(next_node)
                    self.visit_counts[next_node] = self.visit_counts.get(next_node, 0) + 1
                    is_repeated = self.visit_counts[next_node] > (self.env_cfg["max_revisits_allowed"] + 1)

                    new_dist = shortest_path_distance(self.graph, self.current_node, self.destination_node)
                    if new_dist == float("inf"):
                        new_dist = self._graph_diameter_km
                    progress = prev_dist_to_dest - new_dist

                    reached = self.current_node == self.destination_node
                    event = StepEvent(
                        action_type="move",
                        edge_data=edge,
                        progress_km=progress,
                        is_repeated_node=is_repeated,
                        reached_destination=reached,
                        soc_after=self.soc,
                    )
                    if reached:
                        terminated = True
                        info["action_reason"] = f"Reached destination: {node_name(self.destination_node)}"
                    else:
                        info["action_reason"] = f"Moved to {node_name(next_node)}"
            else:
                event = StepEvent(action_type="invalid")
                info["penalty_reason"] = (
                    f"No neighbor at slot {action} from {node_name(self.current_node)}"
                )

        # ---------------- REWARD ----------------
        reward, breakdown = compute_reward(self.reward_cfg, event)

        if self.soc < self.env_cfg["critical_soc"] and not event.battery_depleted:
            risk_p = battery_risk_penalty(self.reward_cfg, self.soc)
            breakdown["battery_risk_penalty"] = risk_p
            reward += risk_p
            info["penalty_reason"] = info["penalty_reason"] or "Battery SOC below critical threshold"

        if self.steps_taken >= self.max_steps and not terminated:
            truncated = True

        info["penalty"] = round(sum(v for v in breakdown.values() if v < 0), 3)
        info["reward_breakdown"] = breakdown
        info["battery_soc"] = round(self.soc, 4)
        info["current_node"] = self.current_node
        info["current_node_name"] = node_name(self.current_node)
        info["step"] = self.steps_taken
        info["route_taken"] = list(self.route_taken)

        self.step_log.append(
            {
                "step": self.steps_taken,
                "action": int(action),
                "current_node": self.current_node,
                "current_node_name": node_name(self.current_node),
                "battery_soc": round(self.soc, 4),
                "reward": round(reward, 3),
                "penalty": info["penalty"],
                "penalty_reason": info["penalty_reason"],
                "action_reason": info["action_reason"],
            }
        )

        obs = self._build_observation()
        return obs, reward, terminated, truncated, info

    def render(self):
        print(
            f"Step {self.steps_taken} | {node_name(self.current_node)} -> "
            f"{node_name(self.destination_node)} | SOC {self.soc:.2%}"
        )