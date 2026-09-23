"""
agents/train_ppo.py

Trains a PPO agent on EVRoutingEnv using Stable-Baselines3.

Run from project root:
    python agents/train_ppo.py

All hyperparameters come from config.yaml's `training:` section -- change
total_timesteps there rather than editing this file.

WHY PPO: PPO is an on-policy actor-critic method that clips policy updates
to stay close to the previous policy, which makes training noticeably more
stable than vanilla policy gradient methods -- useful here because the
reward signal is a sum of many competing terms (progress, distance,
energy, congestion, charging cost, battery risk) that can otherwise push
gradients around noisily.
"""

import os
import time
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

from agents.model_utils import make_env, load_config, ensure_dirs, get_logger, MODELS_DIR, RESULTS_DIR


class EpisodeLoggerCallback(BaseCallback):
    """Records per-episode reward/length to a CSV as training progresses."""

    def __init__(self, log_path, verbose=0):
        super().__init__(verbose)
        self.log_path = log_path
        self.episode_rewards = []
        self.episode_lengths = []
        self._header_written = False

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                ep_reward = info["episode"]["r"]
                ep_len = info["episode"]["l"]
                self.episode_rewards.append(ep_reward)
                self.episode_lengths.append(ep_len)
                with open(self.log_path, "a") as f:
                    if not self._header_written:
                        f.write("episode,reward,length\n")
                        self._header_written = True
                    f.write(f"{len(self.episode_rewards)},{ep_reward},{ep_len}\n")
        return True


def main():
    ensure_dirs()
    logger = get_logger("train_ppo")
    cfg = load_config()
    train_cfg = cfg["training"]

    logger.info("=" * 60)
    logger.info("TRAINING PPO -- Smart EV-RL")
    logger.info("=" * 60)
    logger.info(f"total_timesteps={train_cfg['total_timesteps']} lr={train_cfg['learning_rate']} "
                f"gamma={train_cfg['gamma']} batch_size={train_cfg['batch_size']} seed={train_cfg['seed']}")

    env = Monitor(make_env())

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=train_cfg["learning_rate"],
        gamma=train_cfg["gamma"],
        batch_size=train_cfg["batch_size"],
        n_steps=256,
        seed=train_cfg["seed"],
        device=train_cfg["device"],
        verbose=1,
    )

    reward_log_path = os.path.join(RESULTS_DIR, "logs", "ppo_episode_rewards.csv")
    if os.path.exists(reward_log_path):
        os.remove(reward_log_path)
    callback = EpisodeLoggerCallback(reward_log_path)

    start = time.time()
    model.learn(total_timesteps=train_cfg["total_timesteps"], callback=callback, progress_bar=False)
    elapsed = time.time() - start

    model_path = os.path.join(MODELS_DIR, "ppo_ev_model.zip")
    model.save(model_path)

    logger.info(f"Training finished in {elapsed:.1f}s")
    logger.info(f"Episodes completed during training: {len(callback.episode_rewards)}")
    if callback.episode_rewards:
        logger.info(f"Last episode reward: {callback.episode_rewards[-1]:.2f}")
        logger.info(f"Mean of last 10 episode rewards: "
                     f"{sum(callback.episode_rewards[-10:]) / len(callback.episode_rewards[-10:]):.2f}")
    logger.info(f"Model saved to: {model_path}")
    logger.info(f"Per-episode reward log: {reward_log_path}")


if __name__ == "__main__":
    main()