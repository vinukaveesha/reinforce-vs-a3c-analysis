# Deep RL Comparison on `InvertedPendulum-v4`

This project implements and compares three methods:

1. `reinforce.py`: Vanilla REINFORCE (Monte Carlo policy gradient)
2. `reinforce_baseline.py`: REINFORCE with baseline subtraction
3. `a3c.py`: A3C-style Advantage Actor-Critic (step-wise TD updates)

## Why these methods differ

- Vanilla REINFORCE uses full episode returns `G_t` directly in the policy gradient.
  - Update signal: `-log_prob(a_t|s_t) * G_t`
  - Issue: high variance because `G_t` can fluctuate heavily.

- REINFORCE + baseline subtracts `V(s_t)` from `G_t`.
  - Advantage: `A_t = G_t - V(s_t)`
  - Policy loss: `-log_prob(a_t|s_t) * A_t`
  - Critic loss: `MSE(V(s_t), G_t)`
  - Benefit: reduced variance while keeping the gradient unbiased.

- A3C-style actor-critic bootstraps with one-step TD targets.
  - Target: `r_t + gamma * V(s_{t+1})`
  - Advantage: `A_t = target - V(s_t)`
  - Policy updates happen every step, so learning is usually faster and more stable than waiting for full episodes.

## File Structure

- `models.py`: Shared policy and value networks
- `reinforce.py`: Vanilla REINFORCE training
- `reinforce_baseline.py`: REINFORCE + baseline training
- `a3c.py`: Step-wise actor-critic training
- `train.py`: Main runner across seeds/methods + result logging
- `plot.py`: Plot all method curves in one graph

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Full Assignment Configuration

This matches your assignment settings exactly:

- Episodes: `5000`
- Seeds: `1 2 3 5 8`
- Environment: `InvertedPendulum-v4`

```bash
python train.py \
  --env-id InvertedPendulum-v4 \
  --episodes 5000 \
  --seeds 1 2 3 5 8 \
  --output-dir results
```

## Plot

```bash
python plot.py --input results/combined_avg.csv --output results/comparison.png
```

## Output Artifacts

- `results/training.log`: progress logs
- `results/config.json`: run configuration
- `results/raw/<method>_seed_<seed>.csv`: reward per episode per seed
- `results/avg/<method>_avg.csv`: mean and std across seeds
- `results/combined_avg.csv`: all method means in one CSV
- `results/comparison.png`: final comparison plot
