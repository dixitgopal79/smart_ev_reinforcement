from pathlib import Path
from typing import Optional

from environment.ev_env import EVRoutingEnv


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = PROJECT_ROOT / "config.yaml"


# ============================================================
# SIMULATION MANAGER
# ============================================================

class SimulationManager:

    def __init__(self):

        self.env: Optional[EVRoutingEnv] = None

        self.seed = 42

        self.route_history = []

        self.reward_history = []

        self.soc_history = []

        self.event_history = []

        self.total_reward = 0.0


    # ========================================================
    # RESET / START
    # ========================================================

    def reset(
        self,
        start_node=0,
        destination_node=11,
        initial_soc=0.70,
        seed=42,
    ):

        self.seed = seed

        self.env = EVRoutingEnv(
            config_path=str(CONFIG_PATH),
            seed=seed,
        )

        observation, info = self.env.reset(
            seed=seed,
            options={
                "start_node": start_node,
                "destination_node": destination_node,
                "initial_soc": initial_soc,
            },
        )

        self.route_history = [
            self.env.current_node
        ]

        self.reward_history = []

        self.soc_history = [
            self.env.soc
        ]

        self.event_history = []

        self.total_reward = 0.0

        return self.get_state()


    # ========================================================
    # STEP
    # ========================================================

    def step(self, action):

        if self.env is None:

            raise RuntimeError(
                "Simulation is not initialized. "
                "Call reset() first."
            )

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = self.env.step(action)


        # Store route

        self.route_history.append(
            self.env.current_node
        )


        # Store reward

        self.reward_history.append(
            float(reward)
        )


        # Store battery

        self.soc_history.append(
            float(self.env.soc)
        )


        # Store event

        self.event_history.append(
            self._clean_info(info)
        )


        # Total reward

        self.total_reward += float(
            reward
        )


        return {
            "observation": observation.tolist(),

            "reward": float(reward),

            "terminated": bool(
                terminated
            ),

            "truncated": bool(
                truncated
            ),

            "info": self._clean_info(
                info
            ),

            "state": self.get_state(),
        }


    # ========================================================
    # GET CURRENT STATE
    # ========================================================

    def get_state(self):

        if self.env is None:

            return {
                "initialized": False
            }


        return {

            "initialized": True,

            "current_node": int(
                self.env.current_node
            ),

            "destination_node": int(
                self.env.destination_node
            ),

            "battery_soc": round(
                float(self.env.soc),
                4,
            ),

            "battery_percent": round(
                float(self.env.soc) * 100,
                2,
            ),

            "battery_capacity_kwh": float(
                self.env.battery_capacity
            ),

            "steps": int(
                self.env.steps_taken
            ),

            "max_steps": int(
                self.env.max_steps
            ),

            "total_reward": round(
                float(self.total_reward),
                3,
            ),

            "route": [
                int(x)
                for x in self.route_history
            ],

            "reward_history": [
                float(x)
                for x in self.reward_history
            ],

            "soc_history": [
                float(x)
                for x in self.soc_history
            ],

            "last_event": (
                self.event_history[-1]
                if self.event_history
                else None
            ),

            "events": self.event_history[-10:],
        }


    # ========================================================
    # ROAD NETWORK
    # ========================================================

    def get_network(self):

        if self.env is None:

            self.reset()


        graph = self.env.graph

        nodes = []

        for node, data in graph.nodes(
            data=True
        ):

            nodes.append({

                "id": int(node),

                "is_charging_station": bool(
                    data.get(
                        "is_charging_station",
                        False,
                    )
                ),

                "available": bool(
                    data.get(
                        "available",
                        True,
                    )
                ),

                "price_per_kwh": float(
                    data.get(
                        "price_per_kwh",
                        0.0,
                    )
                ),

                "max_power_kw": float(
                    data.get(
                        "max_power_kw",
                        0.0,
                    )
                ),

            })


        edges = []

        for u, v, data in graph.edges(
            data=True
        ):

            edges.append({

                "source": int(u),

                "target": int(v),

                "distance_km": float(
                    data.get(
                        "distance_km",
                        0.0,
                    )
                ),

                "traffic_level": float(
                    data.get(
                        "traffic_level",
                        0.0,
                    )
                ),

                "energy_consumption": float(
                    data.get(
                        "energy_consumption",
                        0.0,
                    )
                ),

                "travel_time_min": float(
                    data.get(
                        "travel_time_min",
                        0.0,
                    )
                ),

            })


        return {

            "nodes": nodes,

            "edges": edges,

        }


    # ========================================================
    # CLEAN API DATA
    # ========================================================

    @staticmethod
    def _clean_info(info):

        if info is None:

            return {}


        cleaned = {}


        for key, value in info.items():

            if isinstance(
                value,
                (
                    str,
                    int,
                    float,
                    bool,
                ),
            ) or value is None:

                cleaned[key] = value

            else:

                cleaned[key] = str(
                    value
                )


        return cleaned


# ============================================================
# GLOBAL SIMULATION INSTANCE
# ============================================================

simulation = SimulationManager()