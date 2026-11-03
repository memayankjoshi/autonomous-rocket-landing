# 🚀 Autonomous Rocket Landing using Deep Reinforcement Learning

Autonomous 2D rocket vertical takeoff and landing (VTVL) system trained using **Proximal Policy Optimization (PPO)** in Gymnasium Box2D (`LunarLander-v3`). 

This project explores **reward shaping**, **flight stability control**, and **terminal descent velocity management** inspired by modern booster landing maneuvers (e.g. SpaceX Falcon 9).

---

## 📌 Table of Contents
- [Project Architecture](#project-architecture)
- [Environment Mechanics](#environment-mechanics)
  - [Observation Space](#observation-space)
  - [Action Space](#action-space)
  - [Termination & Success Criteria](#termination--success-criteria)
- [Reward Shaping Formulation](#reward-shaping-formulation)
- [Installation & Quickstart](#installation--quickstart)
- [Training](#training)
- [Evaluation & Benchmarking](#evaluation--benchmarking)
- [Visualization](#visualization)
- [Experimental Results](#experimental-results)

---

## 🏗️ Project Architecture

```
autonomous-rocket-landing/
│
├── configs/
│   └── ppo_config.yaml           # Centralized hyperparameter and environment config
│
├── environment/
│   ├── lunar_lander.py           # Environment builder and outcome tracking wrappers
│   └── reward_shaping.py         # Custom reward function with altitude-coupled tilt penalties
│
├── agents/
│   ├── policy.py                 # Neural network architectures (MLP / LayerNorm extractor)
│   ├── train.py                  # PPO training pipeline with callbacks & monitoring
│   └── evaluate.py               # Deterministic benchmark suite & metrics extractor
│
├── experiments/
│   ├── baseline/                 # Baseline PPO logs & checkpoints
│   ├── shaped_reward/            # Shaped-reward PPO logs & checkpoints
│   └── run_experiments.py        # Automated comparative benchmarking script
│
├── visualization/
│   ├── plot_training.py          # Script for plotting learning curves & metrics
│   └── record_landing.py         # Generates GIFs & videos of landing runs
│
├── models/                       # Saved PyTorch / SB3 model weights
├── logs/                         # TensorBoard event logs and CSV monitors
├── requirements.txt              # Project dependencies
└── README.md
```

---

## 🔬 Environment Mechanics

The system operates in the continuous 2D planar physics simulation provided by Box2D:

### Observation Space (8-dimensional continuous vector)
| Index | Variable | Description | Range |
|---|---|---|---|
| `0` | $x$ | Horizontal position (landing pad centered at 0.0) | $[-1.0, 1.0]$ (approx) |
| `1` | $y$ | Vertical position (ground level at 0.0) | $[0.0, 1.5]$ |
| `2` | $v_x$ | Horizontal linear velocity | $[-\infty, \infty]$ |
| `3` | $v_y$ | Vertical linear velocity | $[-\infty, \infty]$ |
| `4` | $\theta$ | Rocket tilt angle in radians ($0 = \text{upright}$) | $[-\pi, \pi]$ |
| `5` | $\omega$ | Angular velocity (rotational rate) | $[-\infty, \infty]$ |
| `6` | $c_l$ | Left landing leg ground contact flag | $\{0.0, 1.0\}$ |
| `7` | $c_r$ | Right landing leg ground contact flag | $\{0.0, 1.0\}$ |

### Action Space (`Discrete(4)`)
- `0`: **Idle / Coast** (all thrusters off)
- `1`: **Fire Left Thruster** (rotates rocket clockwise / tilts right)
- `2`: **Fire Main Thruster** (provides upward thrust)
- `3`: **Fire Right Thruster** (rotates rocket counter-clockwise / tilts left)

### Termination & Success Criteria
- **Success Criteria**: Lander touches down on pad with both legs ($c_l = 1 \wedge c_r = 1$), soft vertical speed ($|v_y| < 0.35$), minimal lateral drift, and upright tilt ($|\theta| < 0.2\text{ rad}$).
- **Crash Condition**: Body touches terrain, excessive tilt ($|\theta| > 0.5\text{ rad}$), or high vertical impact speed.
- **Solved Benchmark**: Average score $\ge +200$ points over 100 consecutive episodes.

---

## 🎯 Reward Shaping Formulation

While the default environment gives generic distance rewards, rocket descent requires terminal guidance:
1. **Altitude-Coupled Tilt Penalty**:
   $$\mathcal{R}_{\text{tilt}} = - w_{\text{tilt}} \cdot \left(1 + \frac{1}{y + 0.1}\right) \cdot \theta^2$$
   *Allows aggressive orientation corrections at high altitudes, but strictly enforces zero tilt near touchdown.*
2. **Controlled Descent Target**:
   $$\mathcal{R}_{\text{descent}} = - w_{v} \cdot |v_y - v_{\text{target}}(y)|, \quad \text{where } v_{\text{target}}(y) = -0.4y$$
   *Prevents premature hover (wasting propellant) and prevents high-speed slamdowns.*
3. **Angular Damping**:
   $$\mathcal{R}_{\text{spin}} = - w_{\omega} \cdot \omega^2$$
4. **Propellant Conservation**:
   Main engine: $-0.05$ per step, side engines: $-0.01$ per step.
5. **Terminal Touchdown**:
   $+100$ bonus for soft dual-leg landing; $-100$ penalty for crash.

---

## ⚡ Installation & Quickstart

```bash
# 1. Clone repository
git clone https://github.com/memayankjoshi/autonomous-rocket-landing.git
cd autonomous-rocket-landing

# 2. Set up virtual environment
python -m venv .venv

# Windows activation
.venv\Scripts\activate
# Linux/macOS activation
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Test untrained environment
python test_environment.py
```

---

## 🏋️ Training

### 1. Train Shaped-Reward PPO Agent:
```bash
python -m agents.train --timesteps 300000 --seed 42
```

### 2. Train Baseline Agent (Default Reward):
```bash
python -m agents.train --baseline --timesteps 300000 --seed 42
```

### 3. Monitor with TensorBoard:
```bash
tensorboard --logdir logs/
```

---

## 📊 Evaluation & Benchmarking

Run deterministic evaluation across 100 test episodes:
```bash
python -m agents.evaluate --model models/ppo_shaped_seed42/best_model/best_model.zip --episodes 100
```

To run the complete automated comparison (baseline vs shaped):
```bash
python -m experiments.run_experiments --timesteps 150000 --eval-episodes 50
```

---

## 🎥 Visualization & Demos

### Record Landing GIF:
```bash
python -m visualization.record_landing --model models/ppo_shaped_seed42/best_model/best_model.zip --output visualization/landing_demo.gif
```

### Plot Comparative Curves:
```bash
python -m visualization.plot_training --output visualization/comparison_curves.png
```
