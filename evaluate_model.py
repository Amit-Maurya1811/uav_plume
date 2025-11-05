# evaluate_model.py
import argparse
import os
import csv
import numpy as np
from stable_baselines3 import PPO
from envs.grid_plume_env import GridPlumeEnv
import matplotlib.pyplot as plt

def evaluate(model_path, episodes=5, grid_size=24, max_steps=400, save_frames=False, outdir="eval_results"):
    os.makedirs(outdir, exist_ok=True)
    model = PPO.load(model_path, device="cpu")
    results = []

    for ep in range(episodes):
        env = GridPlumeEnv(grid_size=grid_size, n_plumes=1, max_steps=max_steps)
        obs, _ = env.reset()

        # baseline threshold for plume detection
        THRESH = 0.35
        initial_hot_mask = env.true_map > THRESH
        initial_hot_cells = set(zip(*np.nonzero(initial_hot_mask)))  # (y, x)
        initial_hot_count = max(1, len(initial_hot_cells))

        total_reward = 0.0
        violations = 0
        discovered = set()

        # folder to save frames (if enabled)
        frames_dir = os.path.join(outdir, f"ep{ep:02d}_frames")
        if save_frames:
            os.makedirs(frames_dir, exist_ok=True)

        for t in range(max_steps):
            # Predict action using the trained PPO model
            action, _ = model.predict(obs, deterministic=True)

            # Handle scalar / numpy / array actions safely
            try:
                action = int(np.squeeze(action))
            except Exception:
                action = int(action)

            # Step the environment (ignore truncated flag if returned)
            step_result = env.step(int(action))
            if len(step_result) == 5:
                obs, reward, done, _, info = step_result
            else:
                obs, reward, done, info = step_result

            total_reward += float(reward)

            # Track discovered hot cells (convert (x, y) → (y, x))
            discovered = set((y, x) for (x, y) in env.agent["covered"])

            # Track safety violations if any
            if isinstance(info, dict) and info.get("safety_violation", False):
                violations += 1

            # Save periodic frames for visualization
            if save_frames and (t % 5 == 0 or done):
                plt.imshow(env.true_map, origin="lower")
                plt.scatter([env.agent["pos"][0]], [env.agent["pos"][1]], c="r")
                plt.title(f"ep{ep} step {t} batt {env.agent['battery']:.2f} rew {total_reward:.2f}")
                plt.axis("off")
                plt.tight_layout()
                plt.savefig(os.path.join(frames_dir, f"frame_{t:04d}.png"))
                plt.clf()

            if done:
                break

        # Calculate coverage percentage
        coverage_pct = 100.0 * (len(discovered & initial_hot_cells) / initial_hot_count)

        results.append({
            "episode": ep,
            "steps": t + 1,
            "total_reward": total_reward,
            "coverage_pct": coverage_pct,
            "safety_violations": violations,
            "final_battery": env.agent["battery"]
        })

        print(f"EP {ep}: steps={t + 1} reward={total_reward:.3f} coverage={coverage_pct:.2f}% viol={violations}")

    # Save summary as CSV
    csv_path = os.path.join(outdir, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\n✅ Evaluation complete! Results saved to: {outdir}/")
    print(f"Summary CSV: {csv_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate PPO model on GridPlumeEnv")
    parser.add_argument("--model", type=str, default="models/ppo_gridplume_final.zip", help="Path to PPO model")
    parser.add_argument("--episodes", type=int, default=5, help="Number of evaluation episodes")
    parser.add_argument("--grid_size", type=int, default=24, help="Grid size for environment")
    parser.add_argument("--max_steps", type=int, default=400, help="Max steps per episode")
    parser.add_argument("--save_frames", action="store_true", help="Save PNG frames for each episode")
    parser.add_argument("--outdir", type=str, default="eval_results", help="Output directory")
    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        episodes=args.episodes,
        grid_size=args.grid_size,
        max_steps=args.max_steps,
        save_frames=args.save_frames,
        outdir=args.outdir
    )
