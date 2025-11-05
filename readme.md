# 🛩️ UAV Plume Exploration using PPO & Multi-Agent Reinforcement Learning

This repository implements a **UAV-based plume exploration and mapping system** using Reinforcement Learning (RL).  
A UAV (or multiple UAVs) explore a 2D grid environment containing dynamic pollutant plumes.  
The agents learn to maximize **coverage** while minimizing **safety violations**.

---

## 📘 Overview

This project includes:

- ✅ Custom environments for **single-agent** and **multi-agent UAV exploration**
- ✅ Baseline scripted policies: *Random*, *Lawnmower*, and *Hybrid (safe)*
- ✅ PPO (Proximal Policy Optimization) training with Stable-Baselines3
- ✅ Reward shaping for better exploration
- ✅ Evaluation with frame recording
- ✅ GIF visualization of UAV movement
- ✅ Multi-agent evaluation with joint coverage analysis

---

## 🧱 Folder Structure

uav_plume/
├── envs/
│ ├── grid_plume_env.py # Single-agent UAV environment
│ ├── grid_plume_multi_env.py # Two-agent shared environment
│
├── models/ # Trained single-agent PPO models
│ └── ppo_gridplume_final.zip
│
├── models_multi/ # Multi-agent trained PPO models
│ ├── ppo_agent0.zip
│ └── ppo_agent1.zip
│
├── results/ # Plots from baseline comparisons
├── eval_results/ # Single-agent evaluation frames & summaries
├── eval_multi_results/ # Multi-agent evaluation frames, GIFs, and CSVs
│
├── tb_logs/ # TensorBoard logs (single-agent)
├── tb_logs_multi/ # TensorBoard logs (multi-agent)
│
├── train_ppo.py # PPO training (single UAV)
├── train_ppo_multi.py # Train two independent UAVs
├── evaluate_model.py # Evaluate single-agent PPO
├── evaluate_multi.py # Evaluate two agents in shared env
├── make_gif.py # Create GIFs from evaluation frames
├── make_gif_auto.py # Robust auto GIF generator
├── plot_multi_performance.py # Plot coverage & reward from CSV
│
├── compare_random_vs_lawnmower.py # Baseline comparison
├── compare_with_hybrid_safe.py # Safe hybrid vs baselines
│
└── README.md # You are here 🚀


---

## ⚙️ Setup Instructions

### 1. Create and Activate Virtual Environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1   # (Windows PowerShell)

2. Install Dependencies
python -m pip install stable-baselines3 gymnasium numpy matplotlib imageio pillow

🚀 Running the Project
1. Run Baselines
python .\compare_random_vs_lawnmower.py
python .\compare_with_hybrid_safe.py


📁 Output: results/ directory with coverage and reward comparison plots.

2. Train PPO (Single Agent)
python .\train_ppo.py
tensorboard --logdir tb_logs


🧠 Trains the UAV with PPO for plume exploration.
🗂️ Model saved as: models/ppo_gridplume_final.zip

3. Evaluate PPO
python .\evaluate_model.py --model models/ppo_gridplume_final.zip --episodes 5 --save_frames


📁 Outputs:

eval_results/ep00_frames/ (PNG frames)

eval_results/summary.csv (episode stats)

4. Create GIFs
python .\make_gif.py
# or the automatic version:
python .\make_gif_auto.py


🎞️ Output: eval_results/ep00_traj.gif etc.

5. Train Two Independent Agents (Multi-Agent Setup)
python .\train_ppo_multi.py


🗂️ Models saved under:

models_multi/
 ├── ppo_agent0.zip
 └── ppo_agent1.zip

6. Evaluate Multi-Agent System
python .\evaluate_multi.py


📁 Outputs:

eval_multi_results/epXX_frames/

eval_multi_results/summary.csv

7. Generate GIFs for Multi-Agent Evaluation
python .\make_gif_auto.py


🎥 Output: eval_multi_results/ep00_traj.gif, etc.

8. Plot Multi-Agent Coverage & Reward
python .\plot_multi_performance.py


📈 Outputs:

eval_multi_results/coverage_plot.png

eval_multi_results/reward_plot.png

🧠 Key Implementation Details
Feature	Description
Environment	2D grid; moving plume modeled as Gaussian fields with random wind drift
Observation (Single UAV)	[x, y, battery, sensor_reading]
Action Space	Discrete(5): stay, up, down, left, right
Reward	+1 for plume detection, +0.02 for new cell, −2 for safety violation, −0.01 per step
Safety	Penalized for entering plume core (>0.9 concentration)
Training	PPO (Stable-Baselines3), MlpPolicy, configurable timesteps, logs via TensorBoard
Evaluation	Saves per-step frames and summary CSV
Visualization	GIFs via imageio, plots via matplotlib
🛠️ Common Errors & Fixes
Error	Cause	Fix
'pip' not recognized	Python PATH not set	Use python -m pip install ...
too many / not enough values to unpack	Env step/reset returns wrong tuple	Ensure reset() → (obs, info) and step() → (obs, reward, terminated, truncated, info)
ValueError: observation shape	PPO expects flat (4,) but got (1,4)	Flatten or pad obs (done in final scripts)
TabError	Mixed tabs/spaces	Use spaces only; use provided clean scripts
ModuleNotFoundError: imageio	Missing dependency	python -m pip install imageio pillow
📊 Outputs & Where to Find Them
Output Type	Location
PPO Model	models/ppo_gridplume_final.zip
TensorBoard Logs	tb_logs/
Evaluation Frames	eval_results/epXX_frames/
GIF Animations	eval_results/epXX_traj.gif, eval_multi_results/epXX_traj.gif
Episode Summary	eval_results/summary.csv, eval_multi_results/summary.csv
Coverage/Reward Plots	eval_multi_results/coverage_plot.png, eval_multi_results/reward_plot.png
🧩 Troubleshooting

If GIFs are not created → ensure --save_frames was used in evaluation.

If coverage is near 0% → increase PPO training timesteps (TOTAL_TIMESTEPS).

If reward highly negative → adjust safety penalty or plume strength.

For smoother exploration → try smaller action penalty and higher new-cell reward.

🧭 Suggested Extensions

MAPPO (Centralized Training): One shared critic for both UAVs.

Communication: Allow agents to share local plume info.

Curriculum Learning: Train on static plume first, then add wind drift.

Dynamic Plume: Randomize plume sigma, strength, and wind each episode.

Real-world Simulation: Add sensor/actuator noise for realism.

🧾 Example Research Metrics
Metric	Description
coverage_pct_union	% of plume area detected by either UAV
violations_sum	Total safety violations across agents
sum_total_reward	Combined reward per episode
final_battery_agentX	Remaining battery (normalized)
🧰 Reproducibility Checklist

Use fixed SEED for plume initialization.

Always activate venv before running scripts.

Keep environment, training, and evaluation consistent.

Log all runs (tb_logs/, summary.csv).

Save model checkpoints (models/, models_multi/).

🧩 Example Commands Summary
# Activate venv
.\venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install stable-baselines3 gymnasium numpy matplotlib imageio pillow

# Train
python .\train_ppo.py
tensorboard --logdir tb_logs

# Evaluate
python .\evaluate_model.py --model models/ppo_gridplume_final.zip --episodes 5 --save_frames
python .\make_gif_auto.py

# Train Multi-agent
python .\train_ppo_multi.py

# Evaluate Multi-agent
python .\evaluate_multi.py
python .\make_gif_auto.py

# Plot Results
python .\plot_multi_performance.py

🏁 Future Work

✅ Integrate centralized critic (MAPPO)

✅ Add UAV communication (shared coverage)

✅ Dynamic wind-field environment

✅ Sensor uncertainty modeling

✅ Deploy on lightweight UAV hardware (Raspberry Pi + onboard inference)

💬 Credits

Developed by Amit Maurya
Assisted by ChatGPT-5 (OpenAI)
Coursework & Research Project on Multi-Agent UAV Plume Exploration (2025)


---

### ✅ How to Use
1. Create a new file:
   ```powershell
   notepad README.md


Paste everything from the block above.

Save and commit it to your repository.