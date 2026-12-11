from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np


def load_data(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def n_step_labels(
    data: dict[str, Any],
    horizon: int,
    gamma: float,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    episodes = data["episodes"]
    agents = data["agents"]
    ticks = data["ticks"]
    rewards = data["rewards"]
    labels = np.zeros(len(rewards), dtype=np.int64)
    returns = np.zeros(len(rewards), dtype=np.float32)

    for episode in np.unique(episodes):
        for agent in np.unique(agents[episodes == episode]):
            index = np.flatnonzero((episodes == episode) & (agents == agent))
            index = index[np.argsort(ticks[index])]
            series = rewards[index].astype(np.float32)
            for position in range(len(index)):
                end = min(len(index), position + horizon)
                steps = end - position
                value = float(
                    np.dot(
                        gamma ** np.arange(steps, dtype=np.float32),
                        series[position:end],
                    )
                )
                returns[index[position]] = value
                labels[index[position]] = 1 if value > threshold else 0

    return labels, returns


def add_labels(
    data: dict[str, Any],
    horizon: int = 5,
    gamma: float = 0.95,
    threshold: float = 0.0,
) -> dict[str, Any]:
    labels, returns = n_step_labels(data, horizon, gamma, threshold)
    data["labels"] = labels
    data["returns"] = returns
    return data


def save_labeled(data: dict[str, Any], path: Path) -> None:
    np.savez(path, **data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Label rule-policy transitions by N-step outcome.")
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("trajectories.npz"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("labeled.npz"))
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--threshold", type=float, default=0.0)
    args = parser.parse_args()

    data = add_labels(load_data(args.input), args.horizon, args.gamma, args.threshold)
    save_labeled(data, args.output)
    positive = int(np.sum(data["labels"]))
    print(
        f"labeled {len(data['labels'])} transitions | positives {positive} "
        f"({positive / len(data['labels']):.1%}) | saved {args.output}"
    )


if __name__ == "__main__":
    main()
