# test_coverage_tracker.py
import numpy as np
import matplotlib.pyplot as plt
from envs.grid_plume_env import GridPlumeEnv
import os

# Parameters
GRID = 24
MAX_STEPS = 300
THRESH = 0.45  # same threshold used in env to consider a cell 'hot'

env = GridPlumeEnv(grid_size=GRID, n_plumes=1, max_steps=MAX_STEPS)
obs, _ = env.reset()

# Determine the initial plume-hot cells (for coverage denominator)
initial_hot_mask = env.true_map > THRESH
initial_hot_cells = set(zip(*np.nonzero(initial_hot_mask)))  # set of (y,x)
initial_hot_count = max(1, len(initial_hot_cells))

# Tracking lists
steps = []
cumulative_rewards = []
instant_rewards = []
coverage_pct = []
battery_levels = []
safety_violations_count = []
cumulative_violations = 0
discovered_hot_cells = set()   # agent.covered stores (x,y) coordinates

total_reward = 0.0

for t in range(MAX_STEPS):
    action = env.action_space.sample()  # random policy; change later to a policy call
    obs, reward, done, _, info = env.step(action)
    total_reward += reward

    # record battery and reward
    battery_levels.append(env.agent['battery'])
    instant_rewards.append(reward)
    cumulative_rewards.append(total_reward)
    steps.append(t)

    # update discovered hot cells (env.agent['covered'] stores (x,y))
    # convert to (y,x) set for comparison (env.agent stores (x,y))
    discovered_hot_cells = set((y,x) for (x,y) in env.agent['covered'])

    # compute coverage relative to initial hot cell set (fixed baseline)
    cov_pct = 100.0 * (len(discovered_hot_cells & initial_hot_cells) / initial_hot_count)
    coverage_pct.append(cov_pct)

    # safety violation handling
    if info and isinstance(info, dict) and info.get('safety_violation', False):
        cumulative_violations += 1
    safety_violations_count.append(cumulative_violations)

    # occasionally render to visualize (comment out if you don't want popups)
    if t % 60 == 0:
        print(f"t={t} reward={reward:.3f} battery={env.agent['battery']:.2f} coverage={cov_pct:.1f}% violations={cumulative_violations}")
        env.render()

    if done:
        print("Episode finished at step", t)
        break

# Final summary
print("\n=== Run summary ===")
print(f"Total reward: {total_reward:.3f}")
print(f"Final battery: {env.agent['battery']:.3f}")
print(f"Initial hot cells (baseline): {initial_hot_count}")
print(f"Discovered hot cells: {len(discovered_hot_cells & initial_hot_cells)}")
print(f"Final coverage (% of initial hot cells): {coverage_pct[-1]:.2f}%")
print(f"Total safety violations: {cumulative_violations}")

# Create results folder
out_dir = "results"
os.makedirs(out_dir, exist_ok=True)

# Plot: Coverage %
plt.figure(figsize=(6,4))
plt.plot(steps, coverage_pct, label="Coverage % (w.r.t initial plume)")
plt.xlabel("Step")
plt.ylabel("Coverage (%)")
plt.title("Coverage Over Time")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "coverage_over_time.png"))
plt.close()

# Plot: Cumulative reward and per-step reward
plt.figure(figsize=(8,4))
plt.plot(steps, cumulative_rewards, label="Cumulative Reward")
plt.plot(steps, instant_rewards, label="Per-step Reward", alpha=0.4)
plt.xlabel("Step")
plt.ylabel("Reward")
plt.title("Reward (Cumulative and Per-step)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "rewards.png"))
plt.close()

# Plot: Battery and Safety Violations
fig, ax1 = plt.subplots(figsize=(6,4))
ax1.plot(steps, battery_levels, label="Battery", color="tab:blue")
ax1.set_xlabel("Step")
ax1.set_ylabel("Battery level", color="tab:blue")
ax1.tick_params(axis='y', labelcolor="tab:blue")
ax2 = ax1.twinx()
ax2.plot(steps, safety_violations_count, label="Cumulative safety violations", color="tab:red")
ax2.set_ylabel("Safety violations (count)", color="tab:red")
ax2.tick_params(axis='y', labelcolor="tab:red")
plt.title("Battery and Safety Violations Over Time")
fig.tight_layout()
plt.savefig(os.path.join(out_dir, "battery_violations.png"))
plt.close()

print(f"\nSaved plots to ./{out_dir}/")
