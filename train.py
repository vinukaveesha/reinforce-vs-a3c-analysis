"""Main training entrypoint for method comparison.

Runs and compares:
1) Vanilla REINFORCE
2) REINFORCE + baseline subtraction
3) A3C-style actor-critic (step-wise TD updates)

Outputs:
- per-seed reward logs (CSV)
- averaged reward curves across seeds (CSV)
- combined averaged CSV for plotting
- plain-text training log
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from a3c import train_a3c
from reinforce import train_reinforce
from reinforce_baseline import train_reinforce_baseline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RL methods on InvertedPendulum-v4")
    parser.add_argument("--env-id", type=str, default="InvertedPendulum-v4")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--gamma", type=float, default=0.99)

    # Shared hyperparameters used across methods for fair comparison.
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--actor-lr", type=float, default=3e-4)
    parser.add_argument("--critic-lr", type=float, default=1e-3)

    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 5, 8])
    parser.add_argument(
        "--methods",
        nargs="+",
        type=str,
        default=["reinforce", "reinforce_baseline", "a3c"],
        choices=["reinforce", "reinforce_baseline", "a3c"],
    )
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


def save_rewards_csv(path: Path, rewards: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward"])
        for idx, value in enumerate(rewards, start=1):
            writer.writerow([idx, float(value)])


def save_mean_std_csv(path: Path, mean_rewards: np.ndarray, std_rewards: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "mean_reward", "std_reward"])
        for idx, (mean_value, std_value) in enumerate(zip(mean_rewards, std_rewards), start=1):
            writer.writerow([idx, float(mean_value), float(std_value)])


def main() -> None:
    args = parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available.")
    device = torch.device(args.device)

    output_dir = Path(args.output_dir)
    log_path = output_dir / "training.log"
    output_dir.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        print(msg)
        with log_path.open("a") as f:
            f.write(msg + "\n")

    method_fns: dict[str, Callable[..., list[float]]] = {
        "reinforce": train_reinforce,
        "reinforce_baseline": train_reinforce_baseline,
        "a3c": train_a3c,
    }

    # Reset previous training log for a clean run.
    if log_path.exists():
        log_path.unlink()

    run_config = {
        "env_id": args.env_id,
        "episodes": args.episodes,
        "max_steps": args.max_steps,
        "gamma": args.gamma,
        "hidden_size": args.hidden_size,
        "actor_lr": args.actor_lr,
        "critic_lr": args.critic_lr,
        "seeds": args.seeds,
        "methods": args.methods,
        "device": str(device),
    }

    with (output_dir / "config.json").open("w") as f:
        json.dump(run_config, f, indent=2)

    log("=" * 72)
    log("Training started")
    log(json.dumps(run_config, indent=2))
    log("=" * 72)

    combined_mean_curves: dict[str, np.ndarray] = {}

    for method_name in args.methods:
        method_fn = method_fns[method_name]
        seed_curves: list[np.ndarray] = []

        log(f"\n[Method] {method_name}")

        for seed in args.seeds:
            start_t = time.time()
            rewards = method_fn(
                env_id=args.env_id,
                episodes=args.episodes,
                seed=seed,
                gamma=args.gamma,
                actor_lr=args.actor_lr,
                critic_lr=args.critic_lr,
                hidden_size=args.hidden_size,
                max_steps=args.max_steps,
                device=device,
            )
            duration = time.time() - start_t

            rewards_np = np.asarray(rewards, dtype=np.float32)
            if rewards_np.shape[0] != args.episodes:
                raise RuntimeError(
                    f"{method_name} returned {rewards_np.shape[0]} episodes, expected {args.episodes}."
                )

            save_rewards_csv(output_dir / "raw" / f"{method_name}_seed_{seed}.csv", rewards_np)
            seed_curves.append(rewards_np)

            window = min(100, rewards_np.shape[0])
            trailing_mean = float(np.mean(rewards_np[-window:]))
            log(
                f"  seed={seed} | episodes={rewards_np.shape[0]} | "
                f"final_reward={rewards_np[-1]:.2f} | "
                f"last_{window}_mean={trailing_mean:.2f} | "
                f"time={duration:.1f}s"
            )

        stacked = np.stack(seed_curves, axis=0)
        mean_curve = np.mean(stacked, axis=0)
        std_curve = np.std(stacked, axis=0)

        save_mean_std_csv(output_dir / "avg" / f"{method_name}_avg.csv", mean_curve, std_curve)
        combined_mean_curves[method_name] = mean_curve

        final_mean = float(mean_curve[-1])
        final_std = float(std_curve[-1])
        log(f"  -> {method_name} mean final reward: {final_mean:.2f} +/- {final_std:.2f}")

    # Save combined means to one CSV for plotting all methods in the same graph.
    combined_path = output_dir / "combined_avg.csv"
    with combined_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", *args.methods])
        for ep in range(args.episodes):
            row = [ep + 1]
            for m in args.methods:
                row.append(float(combined_mean_curves[m][ep]))
            writer.writerow(row)

    log("\nTraining finished.")
    log(f"Saved logs and CSV files under: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
