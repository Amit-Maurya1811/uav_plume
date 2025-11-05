# evaluate_multi.py
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from envs.grid_plume_multi_env import GridPlumeMultiEnv


def safe_int_action(a):
    """Convert action returned by SB3 to int safely."""
    try:
        return int(np.squeeze(a))
    except Exception:
        return int(a)


def evaluate_multi(model_paths, episodes=5, grid_size=24, max_steps=400,
                   save_frames=True, outdir="eval_multi_results", thresh=0.35):
    os.makedirs(outdir, exist_ok=True)

    # Load both trained PPO models
    models = [PPO.load(p, device="cpu") for p in model_paths]
    results = []

    for ep in range(episodes):
        env = GridPlumeMultiEnv(grid_size=grid_size, n_plumes=1, max_steps=max_steps)
        obs_list, _ = env.reset()

        # Baseline hot cells (frozen at start)
        initial_hot_mask = env.true_map > thresh
        initial_hot_cells = set(zip(*np.nonzero(initial_hot_mask)))  # (y, x)
        initial_hot_count = max(1, len(initial_hot_cells))

        total_rewards_episode = [0.0 for _ in models]
        total_violations_episode = [0 for _ in models]

        frames_dir = os.path.join(outdir, f"ep{ep:02d}_frames")
        if save_frames:
            os.makedirs(frames_dir, exist_ok=True)

        for t in range(max_steps):
            actions = []
            for i, model in enumerate(models):
                # Ensure correct observation shape and pad if needed
                obs_input = np.array(obs_list[i], dtype=np.float32).flatten()
                expected_shape = model.observation_space.shape[0]
                if obs_input.shape[0] < expected_shape:
                    padded = np.zeros(expected_shape, dtype=np.float32)
                    padded[:obs_input.shape[0]] = obs_input
                    obs_input = padded

                a, _ = model.predict(obs_input, deterministic=True)
                actions.append(safe_int_action(a))

            # Step the multi-agent environment
            next_obs_list, rewards, dones, truncs, infos = env.step(actions)

            # Accumulate rewards and safety violations
            for i, r in enumerate(rewards):
                total_rewards_episode[i] += float(r)
            for i, info in enumerate(infos):
                if isinstance(info, dict) and info.get("safety_violation", False):
                    total_violations_episode[i] += 1

            # Save visualization frames every few steps
            if save_frames and (t % 5 == 0 or all(dones)):
                plt.imshow(env.true_map, origin="lower")
                for i, ag in enumerate(env.agents):
                    xs = [p[0] for p in ag["covered"]]
                    ys = [p[1] for p in ag["covered"]]
                    if xs and ys:
                        plt.scatter(xs, ys, s=6, alpha=0.25)
                    plt.scatter([ag["pos"][0]], [ag["pos"][1]], s=60, marker='o',
                                label=f"A{i} bat {ag['battery']:.2f}")
                plt.legend(loc="upper right", fontsize="small")
                plt.title(f"ep{ep} step {t}")
                plt.axis("off")
                plt.tight_layout()
                plt.savefig(os.path.join(frames_dir, f"frame_{t:04d}.png"))
                plt.clf()

            obs_list = next_obs_list

            # End episode if both agents are done
            if all(dones):
                break

        # Compute joint coverage (union of covered cells)
        union_covered = set()
        for ag in env.agents:
            union_covered.update(set((y, x) for (x, y) in ag["covered"]))
        coverage_pct = 100.0 * (len(union_covered & initial_hot_cells) / initial_hot_count)

        results.append({
            "episode": ep,
            "steps": t + 1,
            "total_reward_agent0": total_rewards_episode[0],
            "total_reward_agent1": total_rewards_episode[1],
            "sum_total_reward": sum(total_rewards_episode),
            "coverage_pct_union": coverage_pct,
            "violations_agent0": total_violations_episode[0],
            "violations_agent1": total_violations_episode[1],
            "violations_sum": sum(total_violations_episode),
            "final_battery_agent0": env.agents[0]["battery"],
            "final_battery_agent1": env.agents[1]["battery"]
        })

        print(f"EP{ep}: steps={t+1} sum_reward={sum(total_rewards_episode):.3f} "
              f"coverage={coverage_pct:.2f}% viol_sum={sum(total_violations_episode)}")

    # Save CSV summary
    csv_path = os.path.join(outdir, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\n✅ Saved multi-agent evaluation results to {outdir}/summary.csv")
    return results


if __name__ == "__main__":
    model_paths = ["models_multi/ppo_agent0.zip", "models_multi/ppo_agent1.zip"]
    evaluate_multi(model_paths, episodes=5, grid_size=24, max_steps=400,
                   save_frames=True, outdir="eval_multi_results")
