"""Fast headless training and deterministic evaluation for Tetris Double DQN."""

from __future__ import annotations

import argparse
import csv
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from rl_backend import ACTIONS, DoubleDQNAgent, Transition
from tetris_env import TetrisEnv


def evaluate(agent: DoubleDQNAgent, games: int, max_steps: int, seed: int) -> dict[str, float]:
    scores, lines, lengths = [], [], []
    for game in range(games):
        env = TetrisEnv(seed + game)
        state = env.state()
        for _ in range(max_steps):
            action, _ = agent.act(state, training=False, legal_mask=env.action_mask())
            state, _, done, info = env.step(action)
            if done:
                break
        scores.append(info["score"])
        lines.append(info["lines"])
        lengths.append(env.steps)
    return {
        "avg_score": float(np.mean(scores)),
        "avg_lines": float(np.mean(lines)),
        "avg_steps": float(np.mean(lengths)),
        "best_score": float(max(scores)),
    }


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    agent = DoubleDQNAgent(args.checkpoint, args.device)
    best_path = args.checkpoint.with_name(f"{args.checkpoint.stem}_best{args.checkpoint.suffix}")

    if args.evaluate_only:
        metrics = evaluate(agent, args.eval_games, args.max_steps, args.seed)
        print_metrics("evaluation", agent.episodes, metrics, agent.epsilon)
        append_metrics(args.metrics_file, agent.episodes, metrics, agent.epsilon)
        return

    for local_episode in range(1, args.episodes + 1):
        env = TetrisEnv(args.seed + agent.episodes + local_episode)
        state = env.state()
        total_reward = 0.0
        for _ in range(args.max_steps):
            mask = env.action_mask()
            action, _ = agent.act(state, training=True, legal_mask=mask)
            next_state, reward, done, info = env.step(action)
            next_mask = (
                np.ones(len(ACTIONS), dtype=np.bool_) if done else env.action_mask()
            )
            agent.remember(Transition(state, action, reward, next_state, done, next_mask))
            agent.learn()
            state, total_reward = next_state, total_reward + reward
            if done:
                break

        agent.episodes += 1
        if local_episode % args.log_every == 0:
            print(
                f"episode={agent.episodes} score={info['score']} lines={info['lines']} "
                f"steps={env.steps} reward={total_reward:.2f} epsilon={agent.epsilon:.3f}"
            )
        if local_episode % args.save_every == 0:
            agent.save()
        if local_episode % args.eval_every == 0:
            metrics = evaluate(agent, args.eval_games, args.max_steps, args.seed + 100_000)
            print_metrics("evaluation", agent.episodes, metrics, agent.epsilon)
            append_metrics(args.metrics_file, agent.episodes, metrics, agent.epsilon)
            if metrics["avg_score"] > agent.best_average:
                agent.best_average = metrics["avg_score"]
                agent.save(best_path)
                print(f"new best checkpoint: {best_path}")

    agent.save()
    print(f"training complete; latest checkpoint: {args.checkpoint}")


def print_metrics(label: str, episode: int, metrics: dict[str, float], epsilon: float) -> None:
    print(
        f"{label} episode={episode} avg_score={metrics['avg_score']:.1f} "
        f"avg_lines={metrics['avg_lines']:.2f} avg_steps={metrics['avg_steps']:.1f} "
        f"best_score={metrics['best_score']:.0f} epsilon={epsilon:.3f}"
    )


def append_metrics(
    path: Path, episode: int, metrics: dict[str, float], epsilon: float
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "timestamp_utc", "episode", "avg_score", "avg_lines",
                "avg_steps", "best_score", "epsilon",
            ),
        )
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "episode": episode,
                **{key: round(value, 4) for key, value in metrics.items()},
                "epsilon": round(epsilon, 6),
            }
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1_000)
    parser.add_argument("--eval-games", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/tetris_dqn.pt"))
    parser.add_argument(
        "--metrics-file", type=Path, default=Path("checkpoints/evaluation_metrics.csv")
    )
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--evaluate-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
