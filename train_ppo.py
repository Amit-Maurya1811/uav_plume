# train_ppo.py
"""
PPO training script for GridPlumeEnv (single-agent).
Saves model to ./models/ppo_gridplume and logs TensorBoard to ./tb_logs/
"""

import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
import gymnasium as gym

from envs.grid_plume_env import GridPlumeEnv

# ---------- Config ----------
ENV_CONFIG = dict(grid_size=24, n_plumes=1, max_steps=400)
TOTAL_TIMESTEPS = 200000   # change as you like
TB_LOGDIR = "tb_logs"
MODELS_DIR = "models"
os.makedirs(TB_LOGDIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ---------- Small wrapper to adapt GridPlumeEnv to SB3 cleanly ----------
class SB3EnvWrapper(gym.Env):
    """
    Wraps your GridPlumeEnv instance to be compatible with SB3 (Gym/Gymnasium API).
    It also stores the initial_hot_cells baseline at reset for easy coverage computation.
    """
    def __init__(self, env_ctor):
        super().__init__()
        self.inner = env_ctor()
        # expose spaces
        self.action_space = self.inner.action_space
        self.observation_space = self.inner.observation_space
        self.initial_hot_cells = set()

    def reset(self, **kwargs):
        # GridPlumeEnv.reset returns (obs, {}) since it's Gymnasium-style in our code
        res = self.inner.reset(**kwargs)
        # support both return styles: (obs, {}) or simply obs
        if isinstance(res, tuple):
            obs = res[0]
            info = res[1] if len(res) > 1 else {}
        else:
            obs = res
            info = {}
        # freeze baseline hot cells for coverage measurement
        try:
            initial_hot_mask = self.inner.true_map > 0.35  # baseline threshold (matches training eval)
            self.initial_hot_cells = set(zip(*np.nonzero(initial_hot_mask)))  # (y,x)
        except Exception:
            self.initial_hot_cells = set()
        # Return observation and info dict (required by VecEnv/Monitor)
        return obs, info


    def step(self, action):
        """
        Unified step wrapper that returns the Gymnasium 5-tuple:
        (obs, reward, terminated, truncated, info)
        It accepts GridPlumeEnv.step outputs of either:
          - (obs, reward, done, info)   [classic 4-tuple]
          - (obs, reward, terminated, truncated, info)  [5-tuple]
        and converts to the 5-tuple form.
        """
        out = self.inner.step(action)

        # If env returned 5 items already
        if isinstance(out, tuple) and len(out) == 5:
            obs, reward, terminated, truncated, info = out
            return obs, float(reward), bool(terminated), bool(truncated), info

        # If env returned 4 items: (obs, reward, done, info)
        if isinstance(out, tuple) and len(out) == 4:
            obs, reward, done, info = out
            # treat `done` as terminated, truncated=False
            return obs, float(reward), bool(done), False, info

        # If env returned something else, try to handle defensively
        # Fallback: assume first 3 are obs,reward,done
        obs = out[0]
        reward = float(out[1]) if len(out) > 1 else 0.0
        done = bool(out[2]) if len(out) > 2 else False
        info = out[3] if len(out) > 3 else {}
        return obs, reward, done, False, info

    # expose helper to compute coverage (for callback)
    def compute_coverage_pct(self):
        if not self.initial_hot_cells:
            return 0.0
        # env.agent['covered'] stores (x,y)
        discovered = set((y, x) for (x, y) in self.inner.agent['covered'])
        return 100.0 * (len(discovered & self.initial_hot_cells) / max(1, len(self.initial_hot_cells)))

    def get_safety_violations(self):
        # We logged cumulative violations per episode in prior scripts; here we read from inner if available
        # The env doesn't store a global counter, but it sets info['safety_violation'] on steps.
        # We cannot retroactively get count here — but we can approximate by checking last step's info if inner stores it.
        return getattr(self.inner, "safety_violations", 0)

# ---------- Callback to log coverage to TensorBoard ----------
class CoverageCallback(BaseCallback):
    """
    Logs coverage (%) per rollout to TensorBoard.
    Also saves checkpoints via an included CheckpointCallback.
    """
    def __init__(self, check_freq: int, save_path: str, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.save_path = save_path
        os.makedirs(save_path, exist_ok=True)
        # also prepare a checkpoint callback to save model weights periodically
        self.chk = CheckpointCallback(save_freq=check_freq, save_path=save_path, name_prefix="ppo_checkpoint")

    def _on_training_start(self) -> None:
        # initialize the internal checkpoint callback correctly (only model required)
        # Some SB3 versions expect init_callback(model) signature.
        try:
            self.chk.init_callback(self.model)
        except TypeError:
            # older/newer SB3 variations: fall back to calling without init (checkpoint callback
            # will still be used via its own methods later). Log the issue if verbose.
            if self.verbose:
                print("Warning: CheckpointCallback.init_callback signature mismatch — skipping init.")


    def _on_step(self) -> bool:
        # every step, but only log at rollout end via self.locals; simpler: log coverage every check_freq calls
        if self.n_calls % self.check_freq == 0:
            try:
                # get the underlying env (this is a DummyVecEnv)
                vec_env = self.training_env
                # try reading the first env's wrapper
                env0 = vec_env.envs[0]
                if hasattr(env0, "compute_coverage_pct"):
                    cov = env0.compute_coverage_pct()
                    # use SB3 logger
                    self.logger.record("train/coverage_pct", float(cov))
                # optionally log battery of agent
                try:
                    batt = float(env0.inner.agent["battery"])
                    self.logger.record("train/agent_battery", batt)
                except Exception:
                    pass
            except Exception as e:
                if self.verbose:
                    print("CoverageCallback error:", e)
            # call checkpoint callback to save model
            self.chk._on_step()
        return True

# ---------- Make environment factory for DummyVecEnv ----------
def make_env():
    def _init():
        env = SB3EnvWrapper(lambda: GridPlumeEnv(**ENV_CONFIG))
        # Monitor for episode-level stats and smoother logging (writes to ./tb_logs/)
        env = Monitor(env)
        return env
    return _init

# ---------- Training ----------
if __name__ == "__main__":
    # build vector env
    vec_env = DummyVecEnv([make_env()])

    # create model
    model = PPO("MlpPolicy", vec_env, verbose=1, tensorboard_log=TB_LOGDIR)

    # coverage callback: log & checkpoint every N steps
    cb = CoverageCallback(check_freq=5000, save_path=os.path.join(MODELS_DIR, "checkpoints"), verbose=1)

    print("Starting training for", TOTAL_TIMESTEPS, "timesteps...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=cb)
    # save final model
    model_path = os.path.join(MODELS_DIR, "ppo_gridplume_final.zip")
    model.save(model_path)
    print("Training finished. Model saved to:", model_path)
