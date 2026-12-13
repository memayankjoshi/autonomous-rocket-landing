# Autonomous Rocket Landing

A 2D rocket learns to land with PPO (Proximal Policy Optimization) on LunarLander-v3 from Gymnasium (Box2D). The main question is reward shaping: how extra reward terms for tilt, descent speed, spin, fuel and smooth thrust change what the agent learns.

Three reward modes are compared:

- `none` (baseline): the standard reward
- `additive`: the standard reward plus shaping terms
- `custom`: a replacement reward

## Layout

- `configs/`: PPO and reward settings (`ppo_config.yaml`)
- `environment/`: environment factory, outcome tracking, reward shaping
- `agents/`: policy networks, `train.py`, `evaluate.py`
- `experiments/`: baseline and shaped runs, `run_experiments.py`
- `visualization/`: training curves and landing GIFs
- `tests/`: unit tests for reward shaping and outcome classification

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train and evaluate

```bash
python -m agents.train --mode additive --timesteps 300000 --seed 42
python -m agents.train --baseline --timesteps 300000 --seed 42
python -m agents.evaluate --model models/ppo_additive_seed42/best_model/best_model.zip --episodes 100
python -m experiments.run_experiments --timesteps 150000 --eval-episodes 50
```

Evaluation always runs on the unshaped LunarLander-v3 environment, so all modes are scored the same way. It reports success rate, crash rate, timeout rate, touchdown and impact speed, and mean original reward.

## Tests

```bash
pytest -v
```
