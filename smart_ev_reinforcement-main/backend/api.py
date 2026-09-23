"""
tests/test_api.py

Run from project root (requires `pip install httpx`):
    python tests/test_api.py
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"
    print("test_health PASSED")


def test_model_info():
    r = client.get("/model-info")
    assert r.status_code == 200
    data = r.json()
    assert data["num_nodes"] == 16
    assert data["action_space_size"] == 5
    print("test_model_info PASSED")


def test_optimize_route_same_node_rejected():
    r = client.post("/optimize-route", json={
        "start_node": 0, "destination_node": 0, "initial_soc": 0.5, "algorithm": "ShortestPath",
    })
    assert r.status_code == 400
    print("test_optimize_route_same_node_rejected PASSED")


def test_optimize_route_shortest_path():
    r = client.post("/optimize-route", json={
        "start_node": 0, "destination_node": 8, "initial_soc": 0.6, "algorithm": "ShortestPath",
    })
    assert r.status_code == 200
    data = r.json()
    assert data["route"][0] == 0
    assert data["route"][-1] == 8
    assert data["total_distance"] > 0
    print("test_optimize_route_shortest_path PASSED")


def test_optimize_route_ppo_if_available():
    info = client.get("/model-info").json()
    r = client.post("/optimize-route", json={
        "start_node": 0, "destination_node": 8, "initial_soc": 0.6, "algorithm": "PPO",
    })
    if info["ppo_available"]:
        assert r.status_code == 200
        print("test_optimize_route_ppo_if_available PASSED (model was loaded)")
    else:
        assert r.status_code == 503
        print("test_optimize_route_ppo_if_available PASSED (correctly reported model not trained)")


if __name__ == "__main__":
    test_health()
    test_model_info()
    test_optimize_route_same_node_rejected()
    test_optimize_route_shortest_path()
    test_optimize_route_ppo_if_available()
    print("\nALL API TESTS PASSED")