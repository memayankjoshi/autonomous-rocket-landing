# Autonomous Rocket Landing

A 2D rocket learns to land with PPO (Proximal Policy Optimization) on LunarLander-v3 from Gymnasium (Box2D). The main question is reward shaping: how extra reward terms for tilt, descent speed, spin, fuel and smooth thrust change what the agent learns.

Two reward modes are compared:

- `none` (baseline): the standard reward
- `additive`: the standard reward plus shaping terms

## Results

PPO, 150k timesteps per run, seed 42. Each policy was then scored over 50 episodes on the unshaped environment.

| | Baseline | Additive shaping |
|---|---|---|
| Clean landing | 44% | **86%** |
| Crash (the game's −100 ending) | 18% | **2%** |
| Timeout | 0% | 2% |
| Mean reward (original) | 202 ± 97 | 235 ± 44 |
| Touchdown speed, clean landings | 0.20 | 0.16 |
| Mean distance from pad | 0.24 | 0.08 |
| Main / side engine use (% of frames) | 40 / 11 | 49 / 26 |

A clean landing means both legs down, upright (tilt ≤ 0.2 rad) and slow (speed ≤ 0.35) when the episode ends. Some episodes end at rest on the ground without meeting that bar. Those are neither clean landings nor crashes, so the rows don't add up to 100%. Touchdown speed is measured at first leg contact.

With the same training budget, shaping nearly doubled the clean-landing rate and almost removed crashes. It also landed closer to the pad and varied less from episode to episode. The price is more side-engine use.

![Training curves](experiments/comparison_curve.png)

The training curve for the shaped run is plotted on its own shaped reward, which includes the penalty terms. That is why it sits lower than the baseline during training, even though it scores higher at evaluation. This is one seed only; more seeds would tighten the numbers.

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
