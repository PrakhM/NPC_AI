from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from xgboost import Booster, DMatrix, XGBClassifier

from label import load_data
from rule_policy import rule_action
from sim_env import SimEnv


def build_matrix(features: np.ndarray, actions: np.ndarray, action_count: int) -> np.ndarray:
    one_hot = np.eye(action_count, dtype=np.float32)[actions]
    return np.hstack([features.astype(np.float32), one_hot])


def train_model(data: dict[str, Any], seed: int, output: Path) -> tuple[Booster, float]:
    action_count = len(data["action_names"])
    matrix = build_matrix(data["features"], data["actions"], action_count)
    labels = data["labels"]
    episodes = np.unique(data["episodes"])
    split = max(1, int(len(episodes) * 0.8))
    train_mask = np.isin(data["episodes"], episodes[:split])
    test_mask = np.isin(data["episodes"], episodes[split:])

    positives = max(1, int(np.sum(labels[train_mask])))
    negatives = max(1, int(np.sum(labels[train_mask] == 0)))
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=120,
        max_depth=3,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=negatives / positives,
        random_state=seed,
        n_jobs=2,
    )
    model.fit(matrix[train_mask], labels[train_mask], verbose=False)
    booster = model.get_booster()
    booster.save_model(str(output))

    accuracy = float("nan")
    if np.any(test_mask):
        predicted = booster.predict(DMatrix(matrix[test_mask])) > 0.5
        accuracy = float(np.mean(predicted.astype(np.int64) == labels[test_mask]))
    return booster, accuracy


def model_actions(booster: Booster, rows: np.ndarray, action_count: int) -> np.ndarray:
    candidates = np.hstack(
        [
            np.repeat(rows, action_count, axis=0),
            np.tile(np.eye(action_count, dtype=np.float32), (len(rows), 1)),
        ]
    )
    probabilities = booster.predict(DMatrix(candidates)).reshape(len(rows), action_count)
    return np.argmax(probabilities, axis=1)


def evaluate_policy(
    booster: Booster | None,
    action_count: int,
    episodes: int,
    max_ticks: int,
    npc_count: int,
    seed: int,
) -> dict[str, Any]:
    config = {"npcCount": npc_count, "maxTicks": max_ticks}
    returns: list[float] = []
    action_counts = np.zeros(action_count, dtype=np.int64)
    with SimEnv(seed=seed, config=config) as env:
        for episode in range(episodes):
            env.reset(seed=seed + episode, config=config, player_hostile=episode % 2 == 0)
            totals: np.ndarray | None = None
            while True:
                rows = np.asarray(env.observe(), dtype=np.float32)
                if booster is None:
                    actions = [rule_action(dict(zip(env.features, row))) for row in rows]
                else:
                    actions = model_actions(booster, rows, action_count).tolist()
                action_counts += np.bincount(actions, minlength=action_count)
                result = env.step(actions)
                rewards = np.asarray(result["rewards"], dtype=np.float32)
                if totals is None:
                    totals = np.zeros(len(rewards), dtype=np.float32)
                totals += rewards
                if result["finished"]:
                    break
            returns.append(float(np.mean(totals)))
    mean = float(np.mean(returns))
    std = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    return {
        "mean": mean,
        "std": std,
        "sem": std / np.sqrt(len(returns)),
        "episodes": len(returns),
        "actions": action_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train XGBoost on outcome-labeled sim transitions.")
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("labeled.npz"))
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("xgb_model.json"))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-ticks", type=int, default=60)
    parser.add_argument("--npc-count", type=int, default=4)
    parser.add_argument("--eval-seed", type=int, default=1000)
    parser.add_argument("--train-seed", type=int, default=1)
    args = parser.parse_args()

    data = load_data(args.data)
    booster, accuracy = train_model(data, args.train_seed, args.model)
    action_count = len(data["action_names"])
    baseline = evaluate_policy(None, action_count, args.episodes, args.max_ticks, args.npc_count, args.eval_seed)
    trained = evaluate_policy(booster, action_count, args.episodes, args.max_ticks, args.npc_count, args.eval_seed)
    print(f"holdout accuracy {accuracy:.3f} | saved {args.model}")
    print(f"eval seeds {args.eval_seed}..{args.eval_seed + args.episodes - 1} ({args.episodes} episodes)")
    for name, stats in (("rule baseline", baseline), ("xgboost policy", trained)):
        mix = " ".join(
            f"{action}={count}"
            for action, count in zip(data["action_names"], stats["actions"])
        )
        print(
            f"{name} | mean {stats['mean']:+.3f} ± std {stats['std']:.3f} "
            f"| SEM {stats['sem']:.3f} | actions {mix}"
        )


if __name__ == "__main__":
    main()
