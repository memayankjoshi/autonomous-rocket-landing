# Autonomous Rocket Landing using Deep Reinforcement Learning

Autonomous 2D rocket vertical takeoff and landing (VTVL) system trained using Proximal Policy Optimization (PPO) in Gymnasium Box2D (LunarLander-v3).

This project investigates reward shaping strategies, altitude-dependent flight attitude constraints, and terminal descent velocity management.

---

## Architecture

```
autonomous-rocket-landing/
|
|-- configs/
|   `-- ppo_config.yaml           # Centralized configuration
|
|-- environment/
|   |-- __init__.py
|   |-- lunar_lander.py           # Environment factory and outcome tracking
|   `-- reward_shaping.py         # Additive and custom reward shaping wrappers
|
|-- agents/
|   |-- __init__.py
|   |-- policy.py                 # Network architectures and policy wrappers
|   |-- train.py                  # PPO training pipeline with independent logging
|   `-- evaluate.py               # Deterministic benchmark and metric extractor
|
|-- experiments/
|   |-- baseline/                 # Baseline logs and checkpoints
|   |-- shaped_reward/            # Additive shaping logs and checkpoints
|   `-- run_experiments.py        # Automated comparative benchmarking script
|
|-- visualization/
|   |-- __init__.py
|   |-- plot_training.py          # Training curve plotting
|   `-- record_landing.py         # GIF/video generation
|
|-- tests/
|   |-- test_reward_shaping.py    # Unit tests for shaping mechanics
|   `-- test_outcomes.py          # Unit tests for outcome classification
|
|-- models/                       # Model checkpoint storage
|-- logs/                         # TensorBoard and monitor logs
|-- requirements.txt              # Pinned dependencies
`-- README.md
```

---

## Environment Mechanics

The system operates in the continuous 2D planar physics simulation provided by Box2D (LunarLander-v3).

### Observation Space (8-dimensional continuous vector)
- `x`: Horizontal position (landing target centered at 0.0)
- `y`: Vertical position (ground level at 0.0)
- `vx`: Horizontal linear velocity
- `vy`: Vertical linear velocity
- `theta`: Orientation angle in radians (0.0 is upright)
- `omega`: Angular velocity
- `left_leg`: Left landing leg ground contact boolean flag
- `right_leg`: Right landing leg ground contact boolean flag

### Action Space (Discrete)
- `0`: Coast / idle (no thrusters fired)
- `1`: Fire left orientation thruster (rotates clockwise / tilts right)
- `2`: Fire main thruster (upward acceleration)
- `3`: Fire right orientation thruster (rotates counter-clockwise / tilts left)

---

## Reward Formulation & Experiment Methodology

Three distinct reward strategies can be trained and compared:

### 1. Additive Reward Shaping (`mode: additive`, default)
The agent receives the full Gymnasium environment reward plus configurable shaping terms:
```
R_total = R_gym + R_tilt + R_vel + R_spin + R_fuel + R_smooth + R_terminal
```
- Altitude-Coupled Tilt Penalty:
  R_tilt = - w_tilt * (1.0 + 1.0 / (y + 0.1)) * (theta ** 2)
  Allows tilt corrections high in flight while enforcing strict upright attitude near touchdown.
- Velocity Management:
  Target descent rate is configured via `vertical_speed_target`:
  v_target(y) = -max(vertical_speed_target, 2.0 * vertical_speed_target * y)
  R_vel = - w_vel * (|vx| * 1.2 + |vy - v_target(y)| * 0.8)
- Angular Damping:
  R_spin = - w_spin * (omega ** 2)
- Fuel Consumption:
  Main engine fire incurs -0.05 * w_fuel; side thrusters incur -0.01 * w_fuel.
- Action Smoothness:
  Penalizes rapid thruster switching between consecutive steps.

### 2. Custom Replacement Reward (`mode: custom`)
Completely replaces the Gymnasium reward with an independent formulation computed from distance, velocity error, attitude, fuel, leg contact bonuses, and terminal landing incentives.

### 3. Baseline (`mode: none`)
Uses the standard, unmodified LunarLander-v3 reward function without any shaping.

---

## Checkpoint Selection & Evaluation Protocol

1. **Consistent Benchmark Environment**:
   Regardless of whether an agent was trained with baseline, additive, or custom rewards, checkpoint selection and model evaluation are always conducted on the original, unshaped LunarLander-v3 environment.
2. **Evaluation Metrics**:
   - Success Rate (%): Dual leg touchdown, upright attitude (|theta| <= 0.2 rad), safe speed (speed <= 0.35), terminated with non-negative terminal reward.
   - Crash Rate (%): Terminal state failing safe landing criteria.
   - Timeout Rate (%): Episode truncated by time limit without landing or crash.
   - Touchdown Speed: Velocity magnitude at touchdown, reported strictly for successful landings.
   - Impact Speed: Velocity magnitude at impact, reported strictly for crashes.
   - Mean Original Reward: Ground-truth LunarLander-v3 return across test episodes.

---

## Installation & Quickstart

### Prerequisites
- Python 3.11 or higher
- Dedicated virtual environment

```bash
# Clone repository
git clone https://github.com/memayankjoshi/autonomous-rocket-landing.git
cd autonomous-rocket-landing

# Create and activate virtual environment
python -m venv .venv

# Windows activation
.venv\Scripts\activate
# Linux/macOS activation
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Running Unit Tests

Run the test suite using pytest:
```bash
pytest -v
```

Tests verify:
- Altitude-dependent tilt penalties (low vs high altitude)
- Configurable vertical_speed_target behavior
- Ground-level behavior and numerical stability
- Fuel penalty scaling
- Terminal landing bonus and crash penalty
- Outcome classification (success, crash, timeout)
- Separate tracking of touchdown and impact speeds

---

## Training

Train an additive reward shaping agent:
```bash
python -m agents.train --mode additive --timesteps 300000 --seed 42
```

Train a baseline unshaped agent:
```bash
python -m agents.train --baseline --timesteps 300000 --seed 42
```

Train a custom replacement reward agent:
```bash
python -m agents.train --mode custom --timesteps 300000 --seed 42
```

Monitor training in TensorBoard:
```bash
tensorboard --logdir logs/
```
Reward components and outcome rates are logged independently under `reward_components/` and `training_outcomes/`.

---

## Evaluation & Benchmarking

Evaluate a saved checkpoint deterministically across 100 test episodes:
```bash
python -m agents.evaluate --model models/ppo_additive_seed42/best_model/best_model.zip --episodes 100
```

Run an automated comparison between baseline and additive models:
```bash
python -m experiments.run_experiments --timesteps 150000 --eval-episodes 50
```

---

## Visualization

Record an evaluation landing as an animated GIF:
```bash
python -m visualization.record_landing --model models/ppo_additive_seed42/best_model/best_model.zip --output visualization/landing_demo.gif
```

Plot comparative training curves:
```bash
python -m visualization.plot_training --output visualization/comparison_curves.png
```
