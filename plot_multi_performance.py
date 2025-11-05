# plot_multi_performance.py
import pandas as pd
import matplotlib.pyplot as plt

# Load saved results
df = pd.read_csv("eval_multi_results/summary.csv")

# Plot coverage % per episode
plt.figure(figsize=(8, 5))
plt.plot(df["episode"], df["coverage_pct_union"], marker="o", label="Coverage % (Union)")
plt.xlabel("Episode")
plt.ylabel("Coverage (%)")
plt.title("Multi-Agent UAV Plume Coverage per Episode")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("eval_multi_results/coverage_plot.png")
plt.show()

# Plot total rewards per episode
plt.figure(figsize=(8, 5))
plt.plot(df["episode"], df["sum_total_reward"], marker="o", color="orange", label="Sum of Total Rewards")
plt.xlabel("Episode")
plt.ylabel("Total Reward (sum of both agents)")
plt.title("Multi-Agent PPO Rewards per Episode")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("eval_multi_results/reward_plot.png")
plt.show()

print("\n✅ Plots saved to eval_multi_results/coverage_plot.png and reward_plot.png")
