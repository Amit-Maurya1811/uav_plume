# compare_with_hybrid_safe.py
import numpy as np
import matplotlib.pyplot as plt
import os
from envs.grid_plume_env import GridPlumeEnv
import random
from collections import deque

# --------- Config ----------
GRID = 24
MAX_STEPS = 400
THRESH = 0.30          # coverage baseline threshold (lower for easier detection)
SEED = 42
OUTDIR = "results"
os.makedirs(OUTDIR, exist_ok=True)

# Safety / detection params
SAFETY_LIMIT = 0.90    # never move into a cell with true_map intensity > SAFETY_LIMIT
DETECT_MIN = 0.25      # hybrid will consider chasing only if reading > DETECT_MIN
DETECT_MAX = 0.80      # and less than DETECT_MAX (avoid chasing extremely hot centers)
HYBRID_CHASE_LIMIT = 15  # max steps to chase a detected cell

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

# ---------------- Safety wrapper ----------------
def safe_action(env, action, safety_limit=SAFETY_LIMIT):
    """
    If the proposed action would move into a cell with intensity > safety_limit,
    override to 'stay' (0). Otherwise return action unchanged.
    """
    if action == 0:
        return 0
    x, y = int(env.agent['pos'][0]), int(env.agent['pos'][1])
    if action == 1:  # up
        nx, ny = x, max(0, y-1)
    elif action == 2:  # down
        nx, ny = x, min(env.grid_size - 1, y+1)
    elif action == 3:  # left
        nx, ny = max(0, x-1), y
    elif action == 4:  # right
        nx, ny = min(env.grid_size - 1, x+1), y
    else:
        return 0
    if env.true_map[ny, nx] > safety_limit:
        return 0
    return action

# Alternative: escape to safest adjacent cell (kept for later use)
def safe_action_escape(env, action, safety_limit=SAFETY_LIMIT):
    a = safe_action(env, action, safety_limit)
    if a != 0:
        return a
    # choose neighbor (including stay) with lowest intensity <= safety_limit if any
    x, y = int(env.agent['pos'][0]), int(env.agent['pos'][1])
    candidates = [(0, x, y), (1, x, max(0, y-1)), (2, x, min(env.grid_size-1, y+1)),
                  (3, max(0, x-1), y), (4, min(env.grid_size-1, x+1), y)]
    best = 0
    best_val = env.true_map[y, x]
    for aa, nx, ny in candidates:
        if nx < 0 or ny < 0 or nx >= env.grid_size or ny >= env.grid_size:
            continue
        val = env.true_map[ny, nx]
        if val <= safety_limit and val < best_val:
            best_val = val
            best = aa
    return best

# ---------------- Agents ----------------
class RandomAgent:
    def __init__(self, env): self.env = env
    def act(self, obs):
        proposed = self.env.action_space.sample()
        return safe_action(self.env, proposed)

class LawnmowerAgent:
    def __init__(self, env, grid_size):
        self.env = env
        self.targets = generate_lawnmower_targets(grid_size)
        self.idx = 0
    def act(self, obs):
        if self.idx >= len(self.targets): 
            return 0
        target = self.targets[self.idx]
        proposed = get_action_towards(self.env.agent['pos'], target)
        if proposed == 0:
            self.idx += 1
            return 0
        return safe_action(self.env, proposed)

class HybridAgent:
    """
    Lawn-mower sweep, but if local sensor reading in patch exceeds DETECT_MIN and
    is below DETECT_MAX, chase that cell for up to chase_limit steps (but always via safe_action).
    """
    def __init__(self, env, grid_size, detect_min=DETECT_MIN, detect_max=DETECT_MAX, chase_limit=HYBRID_CHASE_LIMIT):
        self.env = env
        self.targets = generate_lawnmower_targets(grid_size)
        self.idx = 0
        self.detect_min = detect_min
        self.detect_max = detect_max
        self.chase_target = None
        self.chase_steps_left = 0
        self.chase_limit = chase_limit
        self.grid_size = grid_size

    def act(self, obs):
        # if currently chasing, continue (but respect safety)
        if self.chase_target is not None and self.chase_steps_left > 0:
            proposed = get_action_towards(self.env.agent['pos'], self.chase_target)
            if proposed == 0:
                self.chase_target = None
                self.chase_steps_left = 0
                # continue with lawnmower this step
            else:
                self.chase_steps_left -= 1
                return safe_action(self.env, proposed)

        # inspect local patch: obs layout [3x3 patch flattened | battery | posx | posy]
        patch = obs[:9]
        max_idx = int(np.argmax(patch))
        max_val = float(patch[max_idx])
        # only chase if reading is in a safe-to-chase window
        if (max_val > self.detect_min) and (max_val <= self.detect_max):
            # map patch index to relative offsets (3x3, center index 4)
            center_offset = 1
            row = max_idx // 3
            col = max_idx % 3
            agent_x, agent_y = int(self.env.agent['pos'][0]), int(self.env.agent['pos'][1])
            target_x = agent_x + (col - center_offset)
            target_y = agent_y + (row - center_offset)
            # clip to grid
            target_x = max(0, min(target_x, self.grid_size - 1))
            target_y = max(0, min(target_y, self.grid_size - 1))
            # set as chase target and step towards it
            self.chase_target = (target_x, target_y)
            self.chase_steps_left = self.chase_limit
            proposed = get_action_towards(self.env.agent['pos'], self.chase_target)
            return safe_action(self.env, proposed)

        # otherwise continue lawnmower
        if self.idx >= len(self.targets):
            return 0
        target = self.targets[self.idx]
        proposed = get_action_towards(self.env.agent['pos'], target)
        if proposed == 0:
            self.idx += 1
            return 0
        return safe_action(self.env, proposed)

# ---------------- Episode runner ----------------
def run_episode(env, agent, max_steps=MAX_STEPS, thresh=THRESH, verbose=False):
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
    initial_hot_cells = set(zip(*np.nonzero(initial_hot_mask)))  # (y,x)
    initial_hot_count = max(1, len(initial_hot_cells))

    for t in range(max_steps):
        action = agent.act(obs)
        obs, reward, done, _, info = env.step(action)
        total_reward += reward

        steps.append(t)
        battery_levels.append(env.agent['battery'])
        instant_rewards.append(reward)
        cumulative_rewards.append(total_reward)

        discovered = set((y, x) for (x, y) in env.agent['covered'])
        cov = 100.0 * (len(discovered & initial_hot_cells) / initial_hot_count)
        coverage_pct.append(cov)

        if info and isinstance(info, dict) and info.get('safety_violation', False):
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

# ---------------- Main ----------------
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
    hybrid_agent = HybridAgent(e_hybrid, GRID, detect_min=DETECT_MIN, detect_max=DETECT_MAX, chase_limit=HYBRID_CHASE_LIMIT)

    print("Running Random...")
    r_rand = run_episode(e_rand, rand_agent)
    print("Running Lawnmower...")
    r_lawn = run_episode(e_lawn, lawn_agent)
    print("Running Hybrid (safe)...")
    r_hybrid = run_episode(e_hybrid, hybrid_agent)

    # Plot coverage
    plt.figure(figsize=(7,4))
    plt.plot(r_rand["steps"], r_rand["coverage_pct"], label="Random")
    plt.plot(r_lawn["steps"], r_lawn["coverage_pct"], label="Lawnmower")
    plt.plot(r_hybrid["steps"], r_hybrid["coverage_pct"], label="Hybrid (safe)")
    plt.xlabel("Step"); plt.ylabel("Coverage (%)"); plt.title("Coverage")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "coverage_three_safe.png")); plt.close()

    # Plot cumulative rewards
    plt.figure(figsize=(7,4))
    plt.plot(r_rand["steps"], r_rand["cumulative_rewards"], label="Random")
    plt.plot(r_lawn["steps"], r_lawn["cumulative_rewards"], label="Lawnmower")
    plt.plot(r_hybrid["steps"], r_hybrid["cumulative_rewards"], label="Hybrid (safe)")
    plt.xlabel("Step"); plt.ylabel("Cumulative Reward"); plt.title("Rewards")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "rewards_three_safe.png")); plt.close()

    # Battery
    plt.figure(figsize=(7,4))
    plt.plot(r_rand["steps"], r_rand["battery_levels"], label="Random")
    plt.plot(r_lawn["steps"], r_lawn["battery_levels"], label="Lawnmower")
    plt.plot(r_hybrid["steps"], r_hybrid["battery_levels"], label="Hybrid (safe)")
    plt.xlabel("Step"); plt.ylabel("Battery"); plt.title("Battery")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "battery_three_safe.png")); plt.close()

    # Summary
    print("\nSummary (safe):")
    print("Random:", r_rand["total_reward"], "cov", r_rand["final_coverage_pct"], "viol", r_rand["cumulative_violations"])
    print("Lawnmower:", r_lawn["total_reward"], "cov", r_lawn["final_coverage_pct"], "viol", r_lawn["cumulative_violations"])
    print("Hybrid (safe):", r_hybrid["total_reward"], "cov", r_hybrid["final_coverage_pct"], "viol", r_hybrid["cumulative_violations"])
    print("Saved figures to", OUTDIR)

if __name__ == "__main__":
    main()
