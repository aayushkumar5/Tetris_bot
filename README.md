# Tetris Double DQN

This project connects the browser Tetris game to a PyTorch Double DQN agent. The
agent controls every primitive move: left, right, rotate, soft drop, and hard
drop. Human mode still works without the backend, and AI modes fall back to the
original heuristic if the backend is unavailable.

## Setup

Python 3.10 or newer is recommended.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python rl_backend.py
```

Then open `tetris_ai_learner (1).html` in a browser. The badge should change to
`WS: CONNECTED`.

## Modes

- **Human Player:** arrow keys control the game.
- **AI Training:** epsilon-greedy exploration, replay-memory learning, and model
  saving are enabled. Leave this running to train.
- **AI Play:** loads the saved checkpoint and always selects the highest-value
  action. It does not update the network.

## Fast headless training

Train without rendering the browser. This is much faster and uses the same
state encoding, primitive actions, collision rules, and reward function.

```powershell
# Quick smoke run
python train.py --episodes 10 --eval-every 5 --eval-games 3

# Normal training run
python train.py --episodes 1000 --eval-every 50 --eval-games 20

# Evaluate a saved model without exploration or learning
python train.py --evaluate-only --eval-games 100
```

The trainer masks illegal left, right, and rotation actions during exploration,
policy selection, and target-value calculation. It saves:

- `checkpoints/tetris_dqn.pt`: latest training state
- `checkpoints/tetris_dqn_best.pt`: highest average evaluation score
- `checkpoints/evaluation_metrics.csv`: evaluation history for charts or reports

After headless training, start `rl_backend.py`; the browser automatically uses
the latest checkpoint. Pass the best checkpoint explicitly when desired:

```powershell
python rl_backend.py --checkpoint checkpoints\tetris_dqn_best.pt
```

The checkpoint is written to `checkpoints/tetris_dqn.pt` at the end of every
episode and loaded automatically when the backend starts. Use a different file
with `python rl_backend.py --checkpoint path\model.pt`.

## Reward

Browser and headless training use the same reward for every action:

```text
-0.01
+ 10.0 * cleared_lines^2
+ 1.5  * (holes_before - holes_after)
+ 0.2  * (max_height_before - max_height_after)
+ 0.05 * (bumpiness_before - bumpiness_after)
```

Game over adds a `-10` terminal penalty. This makes line clearing the main goal
while rewarding fewer holes, a lower stack, and a smoother surface. The Tetris
score (`100/300/500/800 * level`) is displayed separately and is not used as the
learning reward.

## Useful commands

```powershell
python -m unittest -v
python train.py --episodes 10 --eval-every 5 --eval-games 3
python rl_backend.py --device cpu
python rl_backend.py --device cuda
```

For a useful personal-project evaluation, show the reward curve and compare the
average score from 20 untrained AI-play games against 20 games after training.
The checked smoke-run outcome and its limitations are documented in `RESULTS.md`.
