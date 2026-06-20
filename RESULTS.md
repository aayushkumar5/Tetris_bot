# Training Results

## Environment

- Date: 2026-06-19
- Device: CPU
- Algorithm: masked Double DQN
- Actions: left, right, rotate, soft drop, hard drop
- Evaluation: 5 deterministic games, maximum 750 steps per game

## Smoke benchmark

| Checkpoint | Episodes | Average score | Average lines | Average steps |
|---|---:|---:|---:|---:|
| Untrained | 0 | 0.0 | 0.0 | 52.0 |
| Latest | 200 | 0.0 | 0.0 | 202.4 |

The early policy survived about 3.9 times longer, confirming that experience
collection, replay learning, checkpoint restoration, and deterministic
evaluation work end to end. It did not clear a line in this short run. Primitive
action control has a much longer reward horizon than choosing a final placement,
so this result should be treated as a pipeline smoke test rather than a trained
final model.

Full evaluation history is generated at
`checkpoints/evaluation_metrics.csv`. For a meaningful score comparison, train
for at least 1,000 episodes and evaluate 100 games.
