from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rule_policy import rule_action
from sim_env import SimEnv


def collect(
    episodes: int,
    max_ticks: int,
    npc_count: int,
    seed: int,
    epsilon: float,
    output: Path,
) -> float:
    config = {"npcCount": npc_count, "maxTicks": max_ticks}
    rng = np.random.default_rng(seed)
    feature_rows: list[np.ndarray] = []
    action_rows: list[int] = []
    reward_rows: list[float] = []
    episode_rows: list[int] = []
    agent_rows: list[int] = []
    tick_rows: list[int] = []
    episode_returns: list[float] = []

    with SimEnv(seed=seed, config=config) as env:
        for episode in range(episodes):
            env.reset(seed=seed + episode, config=config, player_hostile=episode % 2 == 0)
            totals: np.ndarray | None = None
            while True:
                observations = np.asarray(env.observe(), dtype=np.float32)
                actions = []
                for row in observations:
                    if rng.random() < epsilon:
                        actions.append(int(rng.integers(len(env.actions))))
                    else:
                        actions.append(rule_action(dict(zip(env.features, row))))
                result = env.step(actions)
                rewards = np.asarray(result["rewards"], dtype=np.float32)
                if totals is None:
                    totals = np.zeros(len(rewards), dtype=np.float32)
                totals += rewards

                tick = int(result["tick"])
                for agent, action in enumerate(actions):
                    feature_rows.append(observations[agent])
                    action_rows.append(action)
                    reward_rows.append(float(rewards[agent]))
                    episode_rows.append(episode)
                    agent_rows.append(agent)
                    tick_rows.append(tick)
                if result["finished"]:
                    break
            episode_returns.append(float(np.mean(totals)))

        np.savez(
            output,
            features=np.asarray(feature_rows, dtype=np.float32),
            actions=np.asarray(action_rows, dtype=np.int64),
            rewards=np.asarray(reward_rows, dtype=np.float32),
            episodes=np.asarray(episode_rows, dtype=np.int64),
            agents=np.asarray(agent_rows, dtype=np.int64),
            ticks=np.asarray(tick_rows, dtype=np.int64),
            feature_names=np.asarray(env.features),
            action_names=np.asarray(env.actions),
        )

    mean_return = float(np.mean(episode_returns))
    print(f"collected {len(feature_rows)} transitions from {episodes} episodes")
    print(f"exploratory rule policy | mean return {mean_return:+.3f} | saved {output}")
    return mean_return


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect rule-policy trajectories from the sim.")
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--max-ticks", type=int, default=60)
    parser.add_argument("--npc-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epsilon", type=float, default=0.25)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("trajectories.npz"))
    args = parser.parse_args()
    collect(args.episodes, args.max_ticks, args.npc_count, args.seed, args.epsilon, args.output)


if __name__ == "__main__":
    main()
