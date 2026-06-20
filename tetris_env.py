"""Headless Tetris environment matching the browser's primitive-action rules."""

from __future__ import annotations

import random
from typing import Any

import numpy as np

from tetris_core import ACTIONS, COLS, ROWS, encode_state, legal_action_mask


PIECE_SHAPES = {
    "I": ((1, 1, 1, 1),),
    "O": ((1, 1), (1, 1)),
    "T": ((0, 1, 0), (1, 1, 1)),
    "S": ((0, 1, 1), (1, 1, 0)),
    "Z": ((1, 1, 0), (0, 1, 1)),
    "J": ((1, 0, 0), (1, 1, 1)),
    "L": ((0, 0, 1), (1, 1, 1)),
}


class TetrisEnv:
    def __init__(self, seed: int | None = None) -> None:
        self.random = random.Random(seed)
        self.board = np.zeros((ROWS, COLS), dtype=np.int8)
        self.piece: dict[str, Any] = {}
        self.next_piece: dict[str, Any] = {}
        self.score = 0
        self.lines = 0
        self.level = 1
        self.steps = 0
        self.reset()

    def _random_piece(self) -> dict[str, Any]:
        key = self.random.choice(tuple(PIECE_SHAPES))
        return {"key": key, "shape": np.asarray(PIECE_SHAPES[key], dtype=np.int8), "x": 3, "y": 0}

    def reset(self) -> np.ndarray:
        self.board.fill(0)
        self.piece = self._random_piece()
        self.next_piece = self._random_piece()
        self.score = self.lines = self.steps = 0
        self.level = 1
        return self.state()

    def _valid(self, shape: np.ndarray, x: int, y: int) -> bool:
        for row, col in np.argwhere(shape != 0):
            board_row, board_col = y + int(row), x + int(col)
            if not (0 <= board_row < ROWS and 0 <= board_col < COLS):
                return False
            if self.board[board_row, board_col]:
                return False
        return True

    def _features(self) -> tuple[int, int, int]:
        heights = []
        holes = 0
        for col in range(COLS):
            occupied = np.flatnonzero(self.board[:, col])
            height = ROWS - int(occupied[0]) if occupied.size else 0
            heights.append(height)
            if occupied.size:
                holes += int(np.count_nonzero(self.board[occupied[0] :, col] == 0))
        bumpiness = sum(abs(heights[i] - heights[i - 1]) for i in range(1, COLS))
        return max(heights), holes, bumpiness

    def message(self) -> dict[str, Any]:
        max_height, holes, bumpiness = self._features()
        return {
            "board": self.board.tolist(),
            "piece": {
                "key": self.piece["key"],
                "shape": self.piece["shape"].tolist(),
                "x": self.piece["x"],
                "y": self.piece["y"],
            },
            "features": {"max_height": max_height, "holes": holes, "bumpiness": bumpiness},
            "lines": self.lines,
        }

    def state(self) -> np.ndarray:
        return encode_state(self.message())

    def action_mask(self) -> np.ndarray:
        return legal_action_mask(self.message())

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, int]]:
        if action not in range(len(ACTIONS)):
            raise ValueError(f"invalid action index: {action}")
        self.steps += 1
        reward = -0.01
        shape, x, y = self.piece["shape"], self.piece["x"], self.piece["y"]

        if ACTIONS[action] == "left" and self._valid(shape, x - 1, y):
            self.piece["x"] -= 1
        elif ACTIONS[action] == "right" and self._valid(shape, x + 1, y):
            self.piece["x"] += 1
        elif ACTIONS[action] == "rotate":
            rotated = np.rot90(shape, k=-1)
            if self._valid(rotated, x, y):
                self.piece["shape"] = rotated
        elif ACTIONS[action] == "hard_drop":
            while self._valid(self.piece["shape"], self.piece["x"], self.piece["y"] + 1):
                self.piece["y"] += 1

        if self._valid(self.piece["shape"], self.piece["x"], self.piece["y"] + 1):
            self.piece["y"] += 1
            return self.state(), reward, False, self.info()

        before_height, before_holes, before_bump = self._features()
        for row, col in np.argwhere(self.piece["shape"] != 0):
            self.board[self.piece["y"] + row, self.piece["x"] + col] = 1

        full_rows = np.all(self.board != 0, axis=1)
        cleared = int(np.count_nonzero(full_rows))
        if cleared:
            remaining = self.board[~full_rows]
            self.board = np.vstack((np.zeros((cleared, COLS), dtype=np.int8), remaining))
            self.score += (0, 100, 300, 500, 800)[cleared] * self.level
            self.lines += cleared
            self.level = self.lines // 10 + 1

        after_height, after_holes, after_bump = self._features()
        reward += (
            cleared * cleared * 10
            + (before_holes - after_holes) * 1.5
            + (before_height - after_height) * 0.2
            + (before_bump - after_bump) * 0.05
        )
        self.piece, self.next_piece = self.next_piece, self._random_piece()
        done = not self._valid(self.piece["shape"], self.piece["x"], self.piece["y"])
        if done:
            reward -= 10
        return self.state(), reward, done, self.info(cleared)

    def info(self, cleared: int = 0) -> dict[str, int]:
        return {"score": self.score, "lines": self.lines, "level": self.level, "cleared": cleared}
