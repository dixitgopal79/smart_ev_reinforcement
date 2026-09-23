"""Loads trained PPO/DQN models once and exposes reload/status helpers."""
from pathlib import Path
from agents.model_utils import MODELS_DIR


class ModelService:
    def __init__(self):
        self.ppo_model = None
        self.dqn_model = None
        self.errors = {}
        self.reload()

    def reload(self):
        self.ppo_model = None
        self.dqn_model = None
        self.errors = {}
        try:
            from stable_baselines3 import PPO
            path = Path(MODELS_DIR) / "ppo_ev_model.zip"
            if path.exists():
                self.ppo_model = PPO.load(str(path), device="cpu")
        except Exception as exc:
            self.errors["PPO"] = str(exc)
        try:
            from stable_baselines3 import DQN
            path = Path(MODELS_DIR) / "dqn_ev_model.zip"
            if path.exists():
                self.dqn_model = DQN.load(str(path), device="cpu")
        except Exception as exc:
            self.errors["DQN"] = str(exc)

    @property
    def ppo_loaded(self):
        return self.ppo_model is not None

    @property
    def dqn_loaded(self):
        return self.dqn_model is not None


model_service = ModelService()
