# train_ppo_multi.py
"""
Train two independent PPO agents (separately) on the single-agent GridPlumeEnv.
After training, you can load both models and run them together in GridPlumeMultiEnv for evaluation.
"""

import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from envs.grid_plume_env import GridPlumeEnv

TOTAL_TIMESTEPS_PER_AGENT = 150000  # train each agent for this many timesteps
MODELS_DIR = "models_multi"
LOG_DIR = "tb_logs_multi"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

def make_single_agent_env():
    def _init():
        return GridPlumeEnv(grid_size=24, n_plumes=1, max_steps=400)
    return _init

if __name__ == "__main__":
    # We'll create one independent vec-env per agent and train sequentially.
    num_agents = 2
    for agent_id in range(num_agents):
        print(f"\n=== Training agent {agent_id} ===")
        vec_env = DummyVecEnv([make_single_agent_env()])
        model = PPO("MlpPolicy", vec_env, verbose=1, tensorboard_log=LOG_DIR)
        model.learn(total_timesteps=TOTAL_TIMESTEPS_PER_AGENT)
        save_path = os.path.join(MODELS_DIR, f"ppo_agent{agent_id}.zip")
        model.save(save_path)
        print(f"Agent {agent_id} finished training and saved to: {save_path}")

    print("\nAll agents trained and saved. You can now evaluate them together using the multi-agent env.")
