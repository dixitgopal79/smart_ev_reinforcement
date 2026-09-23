"""Pydantic models for the Smart EV-RL API."""
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

ALGORITHMS = ("PPO", "DQN", "ShortestPath", "NearestCharger", "RuleBased")

class OptimizeRouteRequest(BaseModel):
    start_node: int = Field(0, ge=0, le=15)
    destination_node: int = Field(8, ge=0, le=15)
    initial_soc: float = Field(0.70, ge=0.02, le=1.0)
    algorithm: str = Field("PPO")

class OptimizeRouteResponse(BaseModel):
    algorithm: str
    success: bool
    route: List[int]
    route_names: List[str]
    soc_at_node: List[float] = []
    charging_nodes: List[int] = []
    total_distance: float
    travel_time: float
    charging_cost: float
    energy_consumed: float
    final_soc: float
    charging_stops: int
    total_reward: float
    total_penalty: float
    failure_reason: Optional[str] = None
    step_log: List[Dict[str, Any]] = []
    model_loaded: bool = False

class EvaluateRequest(BaseModel):
    algorithm: str
    episodes: int = Field(10, ge=1, le=200)

class EvaluateResponse(BaseModel):
    algorithm: str
    episodes: int
    success_rate: float
    avg_distance: float
    avg_travel_time: float
    avg_energy_consumed: float
    avg_charging_cost: float

class HealthResponse(BaseModel):
    status: str
    ppo_model_loaded: bool
    dqn_model_loaded: bool

class TrainRequest(BaseModel):
    algorithm: str
    timesteps: Optional[int] = Field(None, ge=1000, le=2_000_000)

class LocationResponse(BaseModel):
    id: int
    name: str
    x: float
    y: float
    is_charging_station: bool
    price_per_kwh: float = 0.0
    max_power_kw: float = 0.0
