"""
agents/model_utils.py

Small shared helpers for the training/evaluation scripts so train_ppo.py,
train_dqn.py, and evaluate.py don't each re-implement env construction,
logging setup, and directory bootstrapping.
"""

import os
import yaml
import logging
from datetime import datetime

from environment.ev_env import EVRoutingEnv

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
LOGS_DIR = os.path.join(RESULTS_DIR, "logs")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.yaml")


def load_config():
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def make_env(cfg=None):
    """
    Builds a fresh EVRoutingEnv wired to the shared config.yaml.

    IMPORTANT: does NOT accept a `seed` override for graph construction.
    The road network must be built with the SAME seed (config.yaml's
    network.seed) everywhere -- training, evaluation, and all baselines --
    otherwise PPO/DQN would be learning/evaluated on a different city map
    than the one Dijkstra/Rule-Based/Nearest-Charger are solving, making
    the comparison meaningless. Episode-level randomness (starting SOC,
    which start/destination) is controlled separately via env.reset(seed=...).
    """
    return EVRoutingEnv(config_path=CONFIG_PATH)


def ensure_dirs():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "plots"), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "routes"), exist_ok=True)


def get_logger(name: str):
    ensure_dirs()
    log_path = os.path.join(LOGS_DIR, f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fh = logging.FileHandler(log_path)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(sh)

    return logger