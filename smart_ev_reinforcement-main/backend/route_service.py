"""Route execution service using the project's real RL/baseline rollout code."""
from agents.rollout import get_trajectory
from backend.schemas import OptimizeRouteRequest, OptimizeRouteResponse


def optimize_route(req: OptimizeRouteRequest) -> OptimizeRouteResponse:
    allowed = {"PPO", "DQN", "ShortestPath", "NearestCharger", "RuleBased"}
    if req.algorithm not in allowed:
        raise ValueError(f"Unsupported algorithm. Choose one of: {', '.join(sorted(allowed))}")
    traj = get_trajectory(req.algorithm, req.start_node, req.destination_node, req.initial_soc)
    return OptimizeRouteResponse(
        algorithm=traj.algorithm,
        success=traj.success,
        route=traj.route,
        route_names=traj.route_names,
        soc_at_node=traj.soc_at_node,
        charging_nodes=sorted(traj.charging_nodes),
        total_distance=traj.total_distance,
        travel_time=traj.total_time,
        charging_cost=traj.charging_cost,
        energy_consumed=traj.energy_consumed,
        final_soc=traj.soc_at_node[-1] if traj.soc_at_node else 0.0,
        charging_stops=len(traj.charging_nodes) if traj.charging_nodes else 0,
        total_reward=traj.total_reward,
        total_penalty=traj.total_penalty,
        failure_reason=traj.failure_reason or None,
        step_log=traj.step_log,
        model_loaded=traj.model_loaded,
    )
