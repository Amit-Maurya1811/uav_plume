# compare_with_hybrid.py
import numpy as np
import matplotlib.pyplot as plt
import os
from envs.grid_plume_env import GridPlumeEnv
import random
from collections import deque

# Params
GRID = 24
MAX_STEPS = 400
THRESH = 0.40   # NOTE: slightly lower threshold to make detection easier
SEED = 42
OUTDIR = "results"
os.makedirs(OUTDIR, exist_ok=True)

# Actions: 0:stay,1:up,2:down,3:left,4:right
def get_action_towards(current_pos, target_pos):
    cx, cy = int(current_pos[0]), int(current_pos[1])
    tx, ty = int(target_pos[0]), int(target_pos[1])
    if cx < tx:
        return 4
    if cx > tx:
        return 3
    if cy < ty:
        return 2
    if cy > ty:
        return 1
    return 0

def generate_lawnmower_targets(grid_size):
    targets = []
    for y in range(grid_size):
        row = list(range(grid_size))
        if y % 2 == 1:
            row = row[::-1]
        for x in row:
            targets.append((x, y))
    return targets

class RandomAgent:
    def __init__(self, env): self.env = env
    def act(self, obs): return self.env.action_space.sample()

class LawnmowerAgent:
    def __init__(self, env, grid_size):
        self.env = env
        self.targets = generate_lawnmower_targets(grid_size)
        self.idx = 0
    def act(self, obs):
        if self.idx >= len(self.targets): return 0
        target = self.targets[self.idx]
        a = get_action_towards(self.env.agent['pos'], target)
        if a == 0: self.idx += 1
        return a

class HybridAgent:
    """Lawnmower sweep, but if a local sensor reading > DETECT_THRESH, chase that cell
       until it is covered or until chase_limit steps."""
    def __init__(self, env, grid_size, detect_thresh=THRESH, chase_limit=25):
        self.env = env
        self.targets = generate_lawnmower_targets(grid_size)
        self.idx = 0
        self.detect_thresh = detect_thresh
        self.chase_target = None
        self.chase_steps_left = 0
        self.chase_limit = chase_limit
        self.recent_detections = deque(maxlen=50)  # store discovered candidate cells

    def act(self, obs):
        # If currently chasing a target, continue towards it
        if self.chase_target is not None and self.chase_steps_left > 0:
            act = get_action_towards(self.env.agent['pos'], self.chase_target)
            if act == 0:
                # reached chase target -> stop chasing
                self.chase_target = None
                self.chase_steps_left = 0
            else:
                self.chase_steps_left -= 1
                return act

        # If not chasing, read current local patch (obs format: 3x3 patch flattened, battery, pos)
        patch = obs[:9]  # 3x3 flattened
        # find any patch cell with reading above detect threshold
        max_idx = int(np.argmax(patch))
        max_val = float(patch[max_idx])
        if max_val > self.detect_thresh:
            # compute relative coordinates of patch cell
            # patch index mapping: row-major, with center at index 4 (patch 3x3)
            center_offset = 1  # center offset in cells
            row = max_idx // 3
            col = max_idx % 3
            # compute absolute target cell coordinates
            agent_x, agent_y = int(self.env.agent['pos'][0]), int(self.env.agent['pos'][1])
            target_x = agent_x + (col - center_offset)
            target_y = agent_y + (row - center_offset)
            # clip to grid
            target_x = max(0, min(target_x, GRID-1))
            target_y = max(0, min(target_y, GRID-1))
            self.chase_target = (target_x, target_y)
            self.chase_steps_left = self.chase_limit
            # take one step towards it this step
            return get_action_towards(self.env.agent['pos'], self.chase_target)

        # Otherwise, continue lawnmower
        if self.idx >= len(self.targets): return 0
        target = self.targets[self.idx]
        a = get_action_towards(self.env.agent['pos'], target)
        if a == 0:
            self.idx += 1
        return a

def run_episode(env, agent, max_steps=MAX_STEPS, thresh=THRESH):
    obs, _ = env.reset()
    total_reward = 0.0
    steps = []
    cumulative_rewards = []
    instant_rewards = []
    coverage_pct = []
    battery_levels = []
    safety_violations_count = []
    cumulative_violations = 0

    initial_hot_mask = env.true_map > thresh
    initial_hot_cells = set(zip(*np.nonzero(initial_hot_mask)))
    initial_hot_count = max(1, len(initial_hot_cells))

    for t in range(max_steps):
        action = agent.act(obs)
        obs, reward, done, _, info = env.step(action)
        total_reward += reward

        steps.append(t)
        battery_levels.append(env.agent['battery'])
        instant_rewards.append(reward)
        cumulative_rewards.append(total_reward)
        discovered = set((y,x) for (x,y) in env.agent['covered'])
        cov = 100.0 * (len(discovered & initial_hot_cells) / initial_hot_count)
        coverage_pct.append(cov)

        if info.get('safety_violation', False):
            cumulative_violations += 1
        safety_violations_count.append(cumulative_violations)

        if done:
            break

    return {
        "steps": np.array(steps),
        "cumulative_rewards": np.array(cumulative_rewards),
        "instant_rewards": np.array(instant_rewards),
        "coverage_pct": np.array(coverage_pct),
        "battery_levels": np.array(battery_levels),
        "safety_violations_count": np.array(safety_violations_count),
        "total_reward": total_reward,
        "final_coverage_pct": coverage_pct[-1] if coverage_pct else 0.0,
        "cumulative_violations": cumulative_violations
    }

def main():
    np.random.seed(SEED)
    random.seed(SEED)

    # prepare envs
    e_rand = GridPlumeEnv(grid_size=GRID, n_plumes=1, max_steps=MAX_STEPS)
    e_lawn = GridPlumeEnv(grid_size=GRID, n_plumes=1, max_steps=MAX_STEPS)
    e_hybrid = GridPlumeEnv(grid_size=GRID, n_plumes=1, max_steps=MAX_STEPS)

    # seed resets for similar starts
    np.random.seed(SEED); e_rand.reset()
    np.random.seed(SEED); e_lawn.reset()
    np.random.seed(SEED); e_hybrid.reset()

    # agents
    rand_agent = RandomAgent(e_rand)
    lawn_agent = LawnmowerAgent(e_lawn, GRID)
    hybrid_agent = HybridAgent(e_hybrid, GRID, detect_thresh=THRESH, chase_limit=25)

    print("Running Random...")
    r_rand = run_episode(e_rand, rand_agent)
    print("Running Lawnmower...")
    r_lawn = run_episode(e_lawn, lawn_agent)
    print("Running Hybrid...")
    r_hybrid = run_episode(e_hybrid, hybrid_agent)

    # Plot coverage
    plt.figure(figsize=(7,4))
    plt.plot(r_rand["steps"], r_rand["coverage_pct"], label="Random")
    plt.plot(r_lawn["steps"], r_lawn["coverage_pct"], label="Lawnmower")
    plt.plot(r_hybrid["steps"], r_hybrid["coverage_pct"], label="Hybrid")
    plt.xlabel("Step"); plt.ylabel("Coverage (%)"); plt.title("Coverage")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "coverage_three.png")); plt.close()

    # Plot cumulative rewards
    plt.figure(figsize=(7,4))
    plt.plot(r_rand["steps"], r_rand["cumulative_rewards"], label="Random")
    plt.plot(r_lawn["steps"], r_lawn["cumulative_rewards"], label="Lawnmower")
    plt.plot(r_hybrid["steps"], r_hybrid["cumulative_rewards"], label="Hybrid")
    plt.xlabel("Step"); plt.ylabel("Cumulative Reward"); plt.title("Rewards")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "rewards_three.png")); plt.close()

    # Battery
    plt.figure(figsize=(7,4))
    plt.plot(r_rand["steps"], r_rand["battery_levels"], label="Random")
    plt.plot(r_lawn["steps"], r_lawn["battery_levels"], label="Lawnmower")
    plt.plot(r_hybrid["steps"], r_hybrid["battery_levels"], label="Hybrid")
    plt.xlabel("Step"); plt.ylabel("Battery"); plt.title("Battery")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "battery_three.png")); plt.close()

    print("\nSummary:")
    print("Random:", r_rand["total_reward"], "cov", r_rand["final_coverage_pct"], "viol", r_rand["cumulative_violations"])
    print("Lawnmower:", r_lawn["total_reward"], "cov", r_lawn["final_coverage_pct"], "viol", r_lawn["cumulative_violations"])
    print("Hybrid:", r_hybrid["total_reward"], "cov", r_hybrid["final_coverage_pct"], "viol", r_hybrid["cumulative_violations"])
    print("Saved figures to", OUTDIR)

if __name__ == "__main__":
    main()
