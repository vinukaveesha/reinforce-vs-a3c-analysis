"""Plot comparison of averaged reward curves for all methods."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np

# Some environments make ~/.config read-only. Use a local writable cache dir.
os.environ.setdefault("MPLCONFIGDIR", str((Path(".") / ".mplconfig").resolve()))

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot RL method comparison")
    parser.add_argument("--input", type=str, default="results/combined_avg.csv")
    parser.add_argument("--output", type=str, default="results/comparison.png")
    parser.add_argument("--title", type=str, default="InvertedPendulum-v4: Method Comparison")
    return parser.parse_args()


def load_combined_csv(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise RuntimeError("CSV has no header.")

        method_names = [name for name in reader.fieldnames if name != "episode"]
        if not method_names:
            raise RuntimeError("CSV must contain at least one method column.")

        episodes: list[float] = []
        method_values: dict[str, list[float]] = {name: [] for name in method_names}

        for row in reader:
            episodes.append(float(row["episode"]))
            for name in method_names:
                method_values[name].append(float(row[name]))

    episode_arr = np.asarray(episodes, dtype=np.float32)
    curve_arrs = {name: np.asarray(values, dtype=np.float32) for name, values in method_values.items()}
    return episode_arr, curve_arrs


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    episodes, curves = load_combined_csv(input_path)

    plt.figure(figsize=(11, 6))
    for method_name, rewards in curves.items():
        plt.plot(episodes, rewards, linewidth=2, label=method_name)

    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title(args.title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    print(f"Saved plot to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
