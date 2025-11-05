# envs/grid_plume_multi_env.py
import numpy as np
import gymnasium as gym
from gymnasium import spaces

class GridPlumeMultiEnv(gym.Env):
    """
    Two-agent extension of GridPlumeEnv.
    Both agents explore the same plume field independently.
    Each has its own position, battery, and local coverage record.
    """
    metadata = {"render_modes": []}

    def __init__(self, grid_size=24, n_plumes=1, max_steps=400):
        super().__init__()
        self.grid_size = grid_size
        self.n_plumes = n_plumes
        self.max_steps = max_steps
        self.step_count = 0

        # global plume parameters
        self.wind = np.array([0.3, 0.0])
        self.plumes = []
        self.true_map = np.zeros((grid_size, grid_size))

        # two agents
        self.num_agents = 2
        self.agents = []
        for _ in range(self.num_agents):
            self.agents.append({
                "pos": np.random.randint(0, grid_size, size=2),
                "battery": 1.0,
                "covered": set()
            })

        # observation = [agent_x, agent_y, battery, local_reading]
        obs_low = np.array([0, 0, 0.0, 0.0], dtype=np.float32)
        obs_high = np.array([grid_size - 1, grid_size - 1, 1.0, 1.0], dtype=np.float32)
        self.observation_space = spaces.Box(obs_low, obs_high, dtype=np.float32)
        self.action_space = spaces.Discrete(5)  # 0 stay, 1 up, 2 down, 3 left, 4 right

    # -----------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.plumes = []
        for _ in range(self.n_plumes):
            self.plumes.append({
                "center": np.random.rand(2) * self.grid_size,
                "sigma": np.random.uniform(6.0, 10.0),
                "strength": np.random.uniform(0.9, 1.3),
            })
        self._update_true_map()

        for a in self.agents:
            a["pos"] = np.random.randint(0, self.grid_size, size=2)
            a["battery"] = 1.0
            a["covered"] = set()

        obs = [self._get_obs(i) for i in range(self.num_agents)]
        return obs, {}

    # -----------------------
    def _update_true_map(self):
        y, x = np.mgrid[0:self.grid_size, 0:self.grid_size]
        self.true_map = np.zeros((self.grid_size, self.grid_size))
        for p in self.plumes:
            dy, dx = y - p["center"][1], x - p["center"][0]
            self.true_map += p["strength"] * np.exp(-(dx**2 + dy**2) / (2 * p["sigma"]**2))
        self.true_map = np.clip(self.true_map, 0, 1)

    def _get_obs(self, i):
        agent = self.agents[i]
        x, y = agent["pos"]
        reading = float(np.clip(self.true_map[y, x] + 0.04 * np.random.randn(), 0, 1))
        return np.array([x, y, agent["battery"], reading], dtype=np.float32)

    # -----------------------
    def step(self, actions):
        """actions: list/tuple of len=2"""
        assert len(actions) == self.num_agents
        self.step_count += 1
        rewards = [0.0] * self.num_agents
        infos = [{} for _ in range(self.num_agents)]

        # move plume a bit
        for p in self.plumes:
            p["center"] = p["center"] + 0.15 * self.wind + 0.4 * (np.random.rand(2) - 0.5)
            p["center"] = np.clip(p["center"], 0, self.grid_size - 1)
        self._update_true_map()

        for i, agent in enumerate(self.agents):
            if agent["battery"] <= 0:
                continue
            act = actions[i]
            if act == 1:
                agent["pos"][1] = max(0, agent["pos"][1] - 1)
            elif act == 2:
                agent["pos"][1] = min(self.grid_size - 1, agent["pos"][1] + 1)
            elif act == 3:
                agent["pos"][0] = max(0, agent["pos"][0] - 1)
            elif act == 4:
                agent["pos"][0] = min(self.grid_size - 1, agent["pos"][0] + 1)

            agent["battery"] -= 0.01 + 0.004 * (act != 0)

            x, y = int(agent["pos"][0]), int(agent["pos"][1])
            val = float(self.true_map[y, x])
            # rewards
            if (x, y) not in agent["covered"]:
                agent["covered"].add((x, y))
                rewards[i] += 0.02
            if val > 0.45 and (x, y) not in agent["covered"]:
                rewards[i] += 1.0
            if val > 0.9:
                rewards[i] -= 2.0
                infos[i]["safety_violation"] = True
            rewards[i] -= 0.01  # small time cost

        done = self.step_count >= self.max_steps or all(a["battery"] <= 0 for a in self.agents)
        obs = [self._get_obs(i) for i in range(self.num_agents)]
        return obs, rewards, [done]*self.num_agents, [False]*self.num_agents, infos
