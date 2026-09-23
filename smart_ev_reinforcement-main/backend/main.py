"""FastAPI backend + static frontend for Smart EV-RL."""
from pathlib import Path
import os
import subprocess
import sys
import threading

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.schemas import OptimizeRouteRequest, OptimizeRouteResponse, EvaluateRequest, EvaluateResponse, HealthResponse, TrainRequest
from backend.route_service import optimize_route
from backend.model_service import model_service
from agents.model_utils import load_config, RESULTS_DIR, MODELS_DIR
from agents.rollout import get_trajectory
from environment.road_network import build_road_network, node_name, get_charging_stations
from environment.layout import NODE_POSITIONS

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
_cfg = load_config()
_graph = build_road_network(seed=_cfg["network"]["seed"])
_training = {"PPO": False, "DQN": False}
_training_logs = {"PPO": "", "DQN": ""}

app = FastAPI(title="Smart EV-RL", version="2.0.0", description="RL-based EV route and charging optimization API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


def _run_training(algorithm: str):
    try:
        script = ROOT / "agents" / f"train_{algorithm.lower()}.py"
        log_file = ROOT / "results" / "logs" / f"{algorithm.lower()}_web_training.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "w", encoding="utf-8") as log:
            proc = subprocess.run([sys.executable, str(script)], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, text=True)
        _training_logs[algorithm] = log_file.read_text(encoding="utf-8", errors="ignore")[-6000:]
        if proc.returncode == 0:
            model_service.reload()
    finally:
        _training[algorithm] = False

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="healthy", ppo_model_loaded=model_service.ppo_loaded, dqn_model_loaded=model_service.dqn_loaded)

@app.get("/api/config")
def config():
    return {"network": _cfg["network"], "environment": _cfg["environment"], "training": _cfg["training"], "algorithms": ["PPO", "DQN", "ShortestPath", "NearestCharger", "RuleBased"]}

@app.get("/api/network")
def network():
    nodes = []
    for n, data in _graph.nodes(data=True):
        x, y = NODE_POSITIONS[n]
        nodes.append({"id": n, "name": node_name(n), "x": x, "y": y, "is_charging_station": bool(data.get("is_charging_station")), "price_per_kwh": data.get("price_per_kwh", 0), "max_power_kw": data.get("max_power_kw", 0)})
    edges = [{"source": u, "target": v, "distance_km": d["distance_km"], "travel_time_min": d["travel_time_min"], "traffic_level": d["traffic_level"]} for u,v,d in _graph.edges(data=True)]
    return {"nodes": nodes, "edges": edges}

@app.get("/api/models")
def models():
    return {"PPO": model_service.ppo_loaded, "DQN": model_service.dqn_loaded, "errors": model_service.errors}

@app.post("/api/simulation/run", response_model=OptimizeRouteResponse)
def run_simulation(req: OptimizeRouteRequest):
    if req.start_node == req.destination_node:
        raise HTTPException(400, "Start and destination must be different")
    if req.algorithm in ("PPO", "DQN"):
        available = model_service.ppo_loaded if req.algorithm == "PPO" else model_service.dqn_loaded
        if not available:
            raise HTTPException(503, f"{req.algorithm} model is not loaded. Train it first from the Training panel.")
    try:
        return optimize_route(req)
    except Exception as exc:
        raise HTTPException(500, str(exc))

@app.post("/optimize-route", response_model=OptimizeRouteResponse)
def optimize_route_legacy(req: OptimizeRouteRequest):
    return run_simulation(req)

@app.post("/api/evaluate", response_model=EvaluateResponse)
def evaluate(req: EvaluateRequest):
    if req.algorithm in ("PPO", "DQN") and not (model_service.ppo_loaded if req.algorithm == "PPO" else model_service.dqn_loaded):
        raise HTTPException(503, f"{req.algorithm} model is not loaded")
    results=[]
    import numpy as np
    rng=np.random.default_rng(123)
    for _ in range(req.episodes):
        soc=float(rng.uniform(0.2,0.9))
        results.append(get_trajectory(req.algorithm, _cfg["network"]["start_node"], _cfg["network"]["destination_node"], soc))
    n=len(results)
    return EvaluateResponse(algorithm=req.algorithm, episodes=n, success_rate=round(sum(r.success for r in results)/n,3), avg_distance=round(sum(r.total_distance for r in results)/n,2), avg_travel_time=round(sum(r.total_time for r in results)/n,2), avg_energy_consumed=round(sum(r.energy_consumed for r in results)/n,3), avg_charging_cost=round(sum(r.charging_cost for r in results)/n,2))

@app.post("/api/training/start")
def start_training(req: TrainRequest):
    if req.algorithm not in ("PPO", "DQN"):
        raise HTTPException(400, "Only PPO and DQN can be trained")
    if _training[req.algorithm]:
        return {"status": "already_running", "algorithm": req.algorithm}
    if req.timesteps is not None:
        # Training scripts intentionally read config.yaml. Keep the repo's training configuration authoritative.
        # The UI therefore reports the configured timestep rather than silently changing project files.
        _training_logs[req.algorithm] = f"Using config.yaml total_timesteps={_cfg['training']['total_timesteps']}. UI requested {req.timesteps}; config remains unchanged."
    _training[req.algorithm]=True
    threading.Thread(target=_run_training, args=(req.algorithm,), daemon=True).start()
    return {"status":"started", "algorithm":req.algorithm, "configured_timesteps":_cfg["training"]["total_timesteps"]}

@app.get("/api/training/status")
def training_status():
    return {"PPO": {"running":_training["PPO"], "log":_training_logs["PPO"]}, "DQN": {"running":_training["DQN"], "log":_training_logs["DQN"]}}

# Serve frontend after API routes.
app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")

@app.get("/")
def home():
    return FileResponse(str(FRONTEND / "index.html"))
