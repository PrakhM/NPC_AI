from __future__ import annotations

import argparse
from pathlib import Path

from collect import collect
from export_onnx import export
from label import add_labels, load_data, save_labeled
from train_xgb import evaluate_policy, train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run collection, labeling, training, and ONNX export.")
    directory = Path(__file__).resolve().parent
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=1000)
    parser.add_argument("--max-ticks", type=int, default=60)
    parser.add_argument("--npc-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-seed", type=int, default=1)
    parser.add_argument("--epsilon", type=float, default=0.25)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--threshold", type=float, default=0.0)
    args = parser.parse_args()

    trajectories = directory / "trajectories.npz"
    labeled = directory / "labeled.npz"
    model_path = directory / "xgb_model.json"
    onnx_path = directory / "npc_policy.onnx"

    collect(args.episodes, args.max_ticks, args.npc_count, args.seed, args.epsilon, trajectories)
    data = add_labels(load_data(trajectories), args.horizon, args.gamma, args.threshold)
    save_labeled(data, labeled)
    print(f"labeled {len(data['labels'])} transitions | positives {int(data['labels'].sum())}")

    booster, accuracy = train_model(data, args.train_seed, model_path)
    action_count = len(data["action_names"])
    baseline = evaluate_policy(
        None, action_count, args.eval_episodes, args.max_ticks, args.npc_count, args.eval_seed
    )
    trained = evaluate_policy(
        booster, action_count, args.eval_episodes, args.max_ticks, args.npc_count, args.eval_seed
    )
    print(f"holdout accuracy {accuracy:.3f}")
    print(f"eval seeds {args.eval_seed}..{args.eval_seed + args.eval_episodes - 1}")
    for name, stats in (("rule baseline", baseline), ("xgboost policy", trained)):
        mix = " ".join(
            f"{action}={count}"
            for action, count in zip(data["action_names"], stats["actions"])
        )
        print(
            f"{name} | mean {stats['mean']:+.3f} ± std {stats['std']:.3f} "
            f"| SEM {stats['sem']:.3f} | actions {mix}"
        )

    max_error = export(model_path, labeled, onnx_path)
    if max_error > 0.05:
        raise SystemExit(f"ONNX output drifted from XGBoost by {max_error:.4f}")


if __name__ == "__main__":
    main()
