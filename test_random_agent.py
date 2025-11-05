# test_random_agent.py
from envs.grid_plume_env import GridPlumeEnv
import numpy as np

env = GridPlumeEnv(grid_size=24, n_plumes=1, max_steps=200)
obs, _ = env.reset()
total_reward = 0.0

for t in range(200):
    action = env.action_space.sample()
    obs, reward, done, _, info = env.step(action)
    total_reward += reward
    if t % 20 == 0:
        print(f"t={t} reward={reward:.3f} battery={env.agent['battery']:.2f} info={info}")
        env.render()
    if done:
        print("Done at step", t)
        break

print("Total reward:", total_reward)
