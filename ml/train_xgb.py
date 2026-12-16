from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from xgboost import Booster, DMatrix, XGBClassifier

from label import load_data
from rule_policy import rule_action, CLOSE_DISTANCE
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


def always_interact_actions(rows, feature_names, interact_id):
    """Exploit detector: interact when in range, otherwise walk toward the player."""
    distance = list(feature_names).index("player_distance")
    return [interact_id if row[distance] <= CLOSE_DISTANCE else 0 for row in rows]


def _summary(values):
    if not values:
        return {"mean": float("nan"), "std": float("nan"), "sem": float("nan"), "n": 0}
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return {"mean": float(np.mean(values)), "std": std, "sem": std / float(np.sqrt(len(values))), "n": len(values)}


SCENARIOS = ["peaceful", "hostile", "turns_hostile", "calms_down", "burst"]


def evaluate_policy(booster, action_count, episodes, max_ticks, npc_count, seed, baseline="rule"):
    config = {"npcCount": npc_count, "maxTicks": max_ticks, "hostility": "scheduled"}
    returns, scenarios, deaths = [], [], 0
    action_counts = np.zeros(action_count, dtype=np.int64)
    with SimEnv(seed=seed, config=config) as env:
        interact_id = list(env.actions).index("interact")
        for episode in range(episodes):
            state = env.reset(seed=seed + episode, config=config)
            totals = None
            while True:
                rows = np.asarray(env.observe(), dtype=np.float32)
                if booster is not None:
                    actions = model_actions(booster, rows, action_count).tolist()
                elif baseline == "always_interact":
                    actions = always_interact_actions(rows, env.features, interact_id)
                else:
                    actions = [rule_action(dict(zip(env.features, row))) for row in rows]
                action_counts += np.bincount(actions, minlength=action_count)
                result = env.step(actions)
                deaths += sum(1 for e in result["events"] if e["type"] == "death")
                rewards = np.asarray(result["rewards"], dtype=np.float32)
                totals = rewards if totals is None else totals + rewards
                if result["finished"]:
                    break
            returns.append(float(np.mean(totals)))
            scenarios.append(state["scenario"])
    overall = _summary(returns)
    return {
        "mean": overall["mean"], "std": overall["std"], "sem": overall["sem"],
        "episodes": len(returns), "actions": action_counts,
        "scenarios": {s: _summary([r for r, k in zip(returns, scenarios) if k == s]) for s in SCENARIOS},
        "deaths": deaths, "worst": float(min(returns)), "returns": returns,
    }

def evaluate_all(booster, action_count, episodes, max_ticks, npc_count, seed):
    args = (action_count, episodes, max_ticks, npc_count, seed)
    return {
        "rule baseline": evaluate_policy(None, *args, baseline="rule"),
        "always-interact": evaluate_policy(None, *args, baseline="always_interact"),
        "xgboost policy": evaluate_policy(booster, *args),
    }


def print_report(results, action_names, eval_seed, episodes):
    print(f"eval seeds {eval_seed}..{eval_seed + episodes - 1} ({episodes} episodes, same worlds for every policy)")
    short = {"peaceful": "peace", "hostile": "host", "turns_hostile": "turns", "calms_down": "calms", "burst": "burst"}
    print(f"{'policy':16s} | {'overall':>15s} | " + " | ".join(f"{short[k]:>6s}" for k in SCENARIOS) + f" | {'deaths':>6s} | {'worst':>6s}")
    for name, s in results.items():
        cols = " | ".join(f"{s['scenarios'][k]['mean']:+6.2f}" for k in SCENARIOS)
        print(f"{name:16s} | {s['mean']:+7.3f} ±{s['sem']:6.3f} | {cols} | {s['deaths']:6d} | {s['worst']:+6.2f}")
    print("  episodes per scenario: " + ", ".join(f"{k}={results['rule baseline']['scenarios'][k]['n']}" for k in SCENARIOS))
    for name, s in results.items():
        mix = " ".join(f"{a}={c}" for a, c in zip(action_names, s["actions"]))
        print(f"  actions {name:16s} {mix}")

    model, rule = results["xgboost policy"], results["rule baseline"]
    diff = np.asarray(model["returns"]) - np.asarray(rule["returns"])
    paired_sem = float(np.std(diff, ddof=1) / np.sqrt(len(diff)))
    gap = float(np.mean(diff))
    print(f"model - rule (paired by episode): {gap:+.3f} ± {paired_sem:.3f} SEM ({gap / paired_sem:+.1f} SEMs; |z| >= 2 is meaningful)")

    exploit = results["always-interact"]
    if exploit["scenarios"]["hostile"]["mean"] > rule["scenarios"]["hostile"]["mean"]:
        print("WARNING: always-interact beats the rule when the player is always hostile: reward still pays for standing next to danger.")
    if exploit["mean"] > model["mean"]:
        print("WARNING: always-interact beats the model overall: the model has not learned beyond a trivial policy.")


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
    results = evaluate_all(booster, action_count, args.episodes, args.max_ticks, args.npc_count, args.eval_seed)
    print(f"holdout accuracy {accuracy:.3f} | saved {args.model}")
    print_report(results, list(data["action_names"]), args.eval_seed, args.episodes)


if __name__ == "__main__":
    main()
