# envs/grid_plume_env.py
import numpy as np
import gymnasium as gym
from gymnasium import spaces

class GridPlumeEnv(gym.Env):
    """
    Single-agent Gym-style environment for plume mapping prototyping.
    Simple 2D discrete grid, one drone, gaussian plume(s) advected by wind.
    """
    metadata = {"render.modes": ["human"]}

    def __init__(self, grid_size=32, n_plumes=2, max_steps=400):
        super().__init__()
        self.grid_size = grid_size
        self.n_plumes = n_plumes
        self.max_steps = max_steps

        # actions: 0:stay, 1:up,2:down,3:left,4:right
        self.action_space = spaces.Discrete(5)

        # observation: local 3x3 patch thermal readings flattened + battery + xy (norm)
        patch_size = 3
        obs_len = (patch_size**2) + 1 + 2
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_len,), dtype=np.float32)

        self.reset()

    def reset(self, seed=None, options=None):
        self.step_count = 0
        # agent state
        self.agent = {"pos": np.array([np.random.randint(self.grid_size), np.random.randint(self.grid_size)]),
                      "battery": 1.0,
                      "covered": set()}
        # wind vector (constant for now)
        self.wind = np.array([0.3, 0.05])
        # create plumes (centers and sigmas)
        self.plumes = [{"center": np.array([np.random.uniform(0,self.grid_size), np.random.uniform(0,self.grid_size)]),
                        "sigma": np.random.uniform(3.0,6.0),
                        "strength": np.random.uniform(0.6,1.0)} for _ in range(self.n_plumes)]
        self._update_true_map()
        obs = self._get_obs()
        return obs, {}

    def _update_true_map(self):
        x = np.arange(self.grid_size)
        y = np.arange(self.grid_size)
        xx, yy = np.meshgrid(x, y, indexing='xy')
        self.true_map = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        for p in self.plumes:
            cx, cy = p["center"]
            sigma = p["sigma"]
            strength = p["strength"]
            gauss = strength * np.exp(-((xx-cx)**2 + (yy-cy)**2)/(2*sigma**2))
            self.true_map += gauss
        self.true_map = np.clip(self.true_map / (self.true_map.max() + 1e-8), 0.0, 1.0)

    def step(self, action):
        """
        Step the environment.
        Reward shaping added:
         - small positive reward for visiting a new cell (exploration bonus)
         - existing reward for discovering hot cells (intensity > THRESH)
         - existing safety penalty for very high intensity
         - small timestep cost
        """
        # config for rewards
        NEW_CELL_REWARD = 0.02    # reward for visiting any new grid cell
        THRESH = 0.45             # hot-cell threshold for original reward
        # advect plumes (same as before)
        self.step_count += 1
        reward = 0.0
        info = {}

        for p in self.plumes:
            p["center"] = p["center"] + 0.15*self.wind + 0.4*(np.random.rand(2)-0.5)
            p["center"] = np.clip(p["center"], 0, self.grid_size-1)
        self._update_true_map()

        # move agent if battery available
        if self.agent["battery"] > 0:
            if action == 1:
                self.agent["pos"][1] = max(0, self.agent["pos"][1]-1)
            elif action == 2:
                self.agent["pos"][1] = min(self.grid_size-1, self.agent["pos"][1]+1)
            elif action == 3:
                self.agent["pos"][0] = max(0, self.agent["pos"][0]-1)
            elif action == 4:
                self.agent["pos"][0] = min(self.grid_size-1, self.agent["pos"][0]+1)

            # battery drain
            self.agent["battery"] -= 0.01 + 0.004*(action != 0)

        # current cell
        x, y = int(self.agent["pos"][0]), int(self.agent["pos"][1])

        # exploration bonus for visiting new cell
        if not hasattr(self, "visited_cells"):
            self.visited_cells = set()
        if (x, y) not in self.visited_cells:
            reward += NEW_CELL_REWARD
            self.visited_cells.add((x, y))

        # sensor reading (noisy)
        intensity = float(self.true_map[y, x] + 0.04*np.random.randn())
        intensity = float(np.clip(intensity, 0.0, 1.0))

        # reward for discovering hot cells (only when first discovered)
        if intensity > THRESH and (x,y) not in self.agent["covered"]:
            reward += 1.0
            self.agent["covered"].add((x,y))

        # safety penalty for extremely hot cells
        if intensity > 0.9:
            reward -= 2.0
            info['safety_violation'] = True

        # small per-timestep cost to encourage efficiency
        reward -= 0.01

        done = self.step_count >= self.max_steps or self.agent["battery"] <= 0

        obs = self._get_obs()
        # Maintain older API compatibility (both Gym and Gymnasium styles)
        # Return either 4-tuple or 5-tuple depending on the rest of your codebase.
        # We'll return (obs, reward, done, False, info) to be safe for Gymnasium-style callers.
        return obs, reward, done, False, info

    def _get_obs(self):
        ps = 1
        x, y = int(self.agent["pos"][0]), int(self.agent["pos"][1])
        xmin, xmax = max(0,x-ps), min(self.grid_size-1, x+ps)
        ymin, ymax = max(0,y-ps), min(self.grid_size-1, y+ps)
        patch = np.zeros((2*ps+1, 2*ps+1), dtype=np.float32)
        patch[(ymin-y+ps):(ymax-y+ps)+1, (xmin-x+ps):(xmax-x+ps)+1] = self.true_map[ymin:ymax+1, xmin:xmax+1]
        patch = patch.flatten()
        battery = np.array([self.agent["battery"]], dtype=np.float32)
        pos = np.array(self.agent["pos"], dtype=np.float32)/self.grid_size
        obs_vec = np.concatenate([patch, battery, pos]).astype(np.float32)
        return obs_vec

    def render(self, mode="human"):
        import matplotlib.pyplot as plt
        plt.figure(figsize=(5,5))
        plt.imshow(self.true_map, origin='lower')
        plt.scatter([self.agent["pos"][0]], [self.agent["pos"][1]], c='r')
        plt.title(f"Step {self.step_count}  Battery {self.agent['battery']:.2f}")
        plt.show()
