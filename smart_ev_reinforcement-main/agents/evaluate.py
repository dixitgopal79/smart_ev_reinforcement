"""
agents/evaluate.py

Runs N evaluation episodes for a given algorithm (PPO, DQN, or one of the
non-RL baselines) and appends results to results/evaluation_results.csv.

Run from project root:
    python agents/evaluate.py --algorithm PPO --episodes 10
    python agents/evaluate.py --algorithm DQN --episodes 10
    python agents/evaluate.py --algorithm ShortestPath --episodes 10
    python agents/evaluate.py --algorithm NearestCharger --episodes 10
    python agents/evaluate.py --algorithm RuleBased --episodes 10

For PPO/DQN, initial_soc is randomized per episode (0.2-0.9) so the model
is stress-tested across a realistic range of starting battery levels,
matching how baselines are evaluated for a fair comparison.
"""

import os
import argparse
import numpy as np
import pandas as pd

from agents.model_utils import make_env, load_config, ensure_dirs, get_logger, MODELS_DIR, RESULTS_DIR
from environment.road_network import build_road_network
from baselines.shortest_path import run_shortest_path_episode
from baselines.nearest_charger import run_nearest_charger_episode
from baselines.rule_based import run_rule_based_episode

EVAL_CSV = os.path.join(RESULTS_DIR, "evaluation_results.csv")


def evaluate_rl(algorithm: str, n_episodes: int, logger):
    from stable_baselines3 import PPO, DQN

    model_path = os.path.join(MODELS_DIR, f"{algorithm.lower()}_ev_model.zip")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No trained model found at {model_path}. Run agents/train_{algorithm.lower()}.py first."
        )

    cls = PPO if algorithm == "PPO" else DQN
    model = cls.load(model_path)
    env = make_env()

    rows = []
    rng = np.random.default_rng(123)

    for ep in range(n_episodes):
        initial_soc = float(rng.uniform(0.2, 0.9))
        obs, info = env.reset(seed=1000 + ep, options={"initial_soc": initial_soc})
        done = False
        total_reward = 0.0
        total_penalty = 0.0
        invalid_actions = 0
        steps = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            total_reward += reward
            total_penalty += info["penalty"]
            if "No neighbor" in info["penalty_reason"] or "Charge action invalid" in info["penalty_reason"]:
                invalid_actions += 1
            steps += 1
            done = terminated or truncated

        success = env.current_node == env.destination_node
        total_distance = sum(
            env.graph.edges[a, b]["distance_km"]
            for a, b in zip(env.route_taken[:-1], env.route_taken[1:])
        )
        total_time = sum(
            env.graph.edges[a, b]["travel_time_min"]
            for a, b in zip(env.route_taken[:-1], env.route_taken[1:])
        )
        total_cost = sum(c["cost"] for c in env.charging_events)

        row = {
            "algorithm": algorithm,
            "episode": ep + 1,
            "reward": round(total_reward, 3),
            "penalty": round(total_penalty, 3),
            "total_distance": round(total_distance, 2),
            "travel_time": round(total_time, 2),
            "energy_consumed": round(sum(
                env.graph.edges[a, b]["energy_consumption"]
                for a, b in zip(env.route_taken[:-1], env.route_taken[1:])
            ), 3),
            "charging_cost": round(total_cost, 2),
            "charging_stops": len(env.charging_events),
            "final_soc": round(env.soc, 4),
            "success": success,
            "invalid_actions": invalid_actions,
            "steps": steps,
        }
        rows.append(row)
        logger.info(f"[{algorithm}] Episode {ep+1}/{n_episodes} | reward={row['reward']:.2f} "
                    f"success={success} dist={row['total_distance']} cost={row['charging_cost']}")

    return rows


def evaluate_baseline(algorithm: str, n_episodes: int, logger):
    cfg = load_config()
    graph = build_road_network(seed=cfg["network"]["seed"])
    start_node = cfg["network"]["start_node"]
    destination_node = cfg["network"]["destination_node"]

    fn_map = {
        "ShortestPath": run_shortest_path_episode,
        "NearestCharger": run_nearest_charger_episode,
        "RuleBased": run_rule_based_episode,
    }
    fn = fn_map[algorithm]
    rng = np.random.default_rng(123)
    rows = []

    for ep in range(n_episodes):
        initial_soc = float(rng.uniform(0.2, 0.9))
        result = fn(graph, cfg, start_node, destination_node, initial_soc)
        row = {
            "algorithm": result["algorithm"],
            "episode": ep + 1,
            "reward": None,
            "penalty": None,
            "total_distance": result["total_distance"],
            "travel_time": result["total_time"],
            "energy_consumed": result["energy_consumed"],
            "charging_cost": result["charging_cost"],
            "charging_stops": result["charging_stops"],
            "final_soc": result["final_soc"],
            "success": result["success"],
            "invalid_actions": 0,
            "steps": len(result["route"]),
        }
        rows.append(row)
        logger.info(f"[{algorithm}] Episode {ep+1}/{n_episodes} | success={row['success']} "
                    f"dist={row['total_distance']} cost={row['charging_cost']}")

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", required=True,
                         choices=["PPO", "DQN", "ShortestPath", "NearestCharger", "RuleBased"])
    parser.add_argument("--episodes", type=int, default=None)
    args = parser.parse_args()

    ensure_dirs()
    logger = get_logger(f"evaluate_{args.algorithm.lower()}")
    cfg = load_config()
    n_episodes = args.episodes or cfg["evaluation"]["n_episodes"]

    logger.info(f"Evaluating {args.algorithm} over {n_episodes} episodes...")

    if args.algorithm in ("PPO", "DQN"):
        rows = evaluate_rl(args.algorithm, n_episodes, logger)
    else:
        rows = evaluate_baseline(args.algorithm, n_episodes, logger)

    df_new = pd.DataFrame(rows)

    if os.path.exists(EVAL_CSV):
        df_existing = pd.read_csv(EVAL_CSV)
        df_existing = df_existing[df_existing["algorithm"] != rows[0]["algorithm"]]
        df_final = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_final = df_new

    df_final.to_csv(EVAL_CSV, index=False)

    numeric_cols = ["total_distance", "travel_time", "energy_consumed", "charging_cost", "final_soc"]
    logger.info("\n" + "=" * 60)
    logger.info(f"SUMMARY -- {args.algorithm}")
    logger.info("=" * 60)
    logger.info(f"Success rate: {df_new['success'].mean() * 100:.1f}%")
    for col in numeric_cols:
        logger.info(f"{col}: mean={df_new[col].mean():.2f} std={df_new[col].std():.2f} "
                     f"min={df_new[col].min():.2f} max={df_new[col].max():.2f}")
    if df_new["reward"].notna().any():
        logger.info(f"reward: mean={df_new['reward'].mean():.2f} std={df_new['reward'].std():.2f}")
    logger.info(f"\nResults saved to: {EVAL_CSV}")


if __name__ == "__main__":
    main()