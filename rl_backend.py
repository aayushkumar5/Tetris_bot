"""PyTorch Double DQN backend for the browser Tetris client."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
import websockets

from tetris_core import ACTIONS, STATE_SIZE, encode_state, legal_action_mask


class QNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(STATE_SIZE, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, len(ACTIONS)),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.layers(state)


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    next_mask: np.ndarray


class DoubleDQNAgent:
    def __init__(self, checkpoint: Path, device: str | None = None) -> None:
        selected = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(selected)
        self.online = QNetwork().to(self.device)
        self.target = QNetwork().to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = Adam(self.online.parameters(), lr=1e-4)
        self.memory: deque[Transition] = deque(maxlen=50_000)
        self.gamma = 0.99
        self.batch_size = 128
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.9995
        self.training_steps = 0
        self.episodes = 0
        self.best_average = float("-inf")
        self.checkpoint = checkpoint
        self.load()

    def act(
        self, state: np.ndarray, training: bool, legal_mask: np.ndarray | None = None
    ) -> tuple[int, float]:
        mask = np.ones(len(ACTIONS), dtype=np.bool_) if legal_mask is None else legal_mask
        legal_actions = np.flatnonzero(mask)
        if legal_actions.size == 0:
            raise ValueError("state has no legal actions")
        if training and random.random() < self.epsilon:
            return int(random.choice(legal_actions)), 0.0
        with torch.no_grad():
            values = self.online(torch.from_numpy(state).to(self.device).unsqueeze(0))[0]
            tensor_mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
            values = values.masked_fill(~tensor_mask, -torch.inf)
        action = int(values.argmax().item())
        return action, float(values[action].item())

    def remember(self, transition: Transition) -> None:
        self.memory.append(transition)

    def learn(self) -> float | None:
        if len(self.memory) < self.batch_size:
            return None
        batch = random.sample(self.memory, self.batch_size)
        states = torch.as_tensor(np.stack([t.state for t in batch]), device=self.device)
        actions = torch.as_tensor([t.action for t in batch], device=self.device).unsqueeze(1)
        rewards = torch.as_tensor([t.reward for t in batch], dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(np.stack([t.next_state for t in batch]), device=self.device)
        dones = torch.as_tensor([t.done for t in batch], dtype=torch.float32, device=self.device)
        next_masks = torch.as_tensor(
            np.stack([t.next_mask for t in batch]), dtype=torch.bool, device=self.device
        )

        predicted = self.online(states).gather(1, actions).squeeze(1)
        with torch.no_grad():
            online_next = self.online(next_states).masked_fill(~next_masks, -torch.inf)
            next_actions = online_next.argmax(dim=1, keepdim=True)
            next_values = self.target(next_states).gather(1, next_actions).squeeze(1)
            expected = rewards + self.gamma * next_values * (1.0 - dones)

        loss = nn.functional.smooth_l1_loss(predicted, expected)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()

        self.training_steps += 1
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        if self.training_steps % 500 == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path: Path | None = None) -> None:
        destination = path or self.checkpoint
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "online": self.online.state_dict(),
                "target": self.target.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "steps": self.training_steps,
                "episodes": self.episodes,
                "best_average": self.best_average,
            },
            destination,
        )

    def load(self) -> None:
        if not self.checkpoint.exists():
            return
        data = torch.load(self.checkpoint, map_location=self.device, weights_only=False)
        self.online.load_state_dict(data["online"])
        self.target.load_state_dict(data.get("target", data["online"]))
        if "optimizer" in data:
            self.optimizer.load_state_dict(data["optimizer"])
        self.epsilon = float(data.get("epsilon", self.epsilon))
        self.training_steps = int(data.get("steps", 0))
        self.episodes = int(data.get("episodes", 0))
        self.best_average = float(data.get("best_average", self.best_average))


class ClientSession:
    def __init__(self, agent: DoubleDQNAgent) -> None:
        self.agent = agent
        self.previous_state: np.ndarray | None = None
        self.previous_action: int | None = None

    async def handle(self, socket: Any) -> None:
        async for raw in socket:
            try:
                message = json.loads(raw)
                response = self.process(message)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                response = {"type": "error", "message": str(error)}
            if response is not None:
                await socket.send(json.dumps(response))

    def process(self, message: dict[str, Any]) -> dict[str, Any] | None:
        kind = message.get("type")
        if kind == "state":
            state = encode_state(message)
            mask = legal_action_mask(message)
            training = message.get("mode") == "ai_train"
            reward = float(message.get("reward", 0.0))
            if training and self.previous_state is not None and self.previous_action is not None:
                self.agent.remember(
                    Transition(self.previous_state, self.previous_action, reward, state, False, mask)
                )
            loss = self.agent.learn() if training else None
            action, q_max = self.agent.act(state, training, mask)
            self.previous_state, self.previous_action = state, action
            return {
                "type": "action",
                "action": ACTIONS[action],
                "epsilon": self.agent.epsilon,
                "loss": loss,
                "q_max": q_max,
                "memory": len(self.agent.memory),
            }

        if kind == "episode_end":
            if self.previous_state is not None and self.previous_action is not None:
                terminal = np.zeros(STATE_SIZE, dtype=np.float32)
                self.agent.remember(
                    Transition(
                        self.previous_state,
                        self.previous_action,
                        float(message.get("reward", -10.0)),
                        terminal,
                        True,
                        np.ones(len(ACTIONS), dtype=np.bool_),
                    )
                )
                self.agent.learn()
            self.agent.episodes += 1
            self.agent.save()
            self.previous_state = self.previous_action = None
            return {"type": "saved", "episodes": self.agent.episodes}

        if kind == "save":
            self.agent.save()
            return {"type": "saved", "episodes": self.agent.episodes}
        raise ValueError(f"unknown message type: {kind}")


async def serve(host: str, port: int, checkpoint: Path, device: str | None) -> None:
    agent = DoubleDQNAgent(checkpoint, device)
    print(f"Double DQN on {agent.device}; checkpoint: {checkpoint}")
    async with websockets.serve(lambda socket: ClientSession(agent).handle(socket), host, port):
        print(f"Listening on ws://{host}:{port}")
        await asyncio.Future()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/tetris_dqn.pt"))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    try:
        asyncio.run(serve(args.host, args.port, args.checkpoint, args.device))
    except KeyboardInterrupt:
        print("Backend stopped.")


if __name__ == "__main__":
    main()
