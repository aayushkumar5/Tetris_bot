"""Shared Tetris constants, state encoding, and legal-action calculation."""

from __future__ import annotations

from typing import Any

import numpy as np


ROWS, COLS = 20, 10
ACTIONS = ("left", "right", "rotate", "soft_drop", "hard_drop")
PIECES = ("I", "O", "T", "S", "Z", "J", "L")
STATE_SIZE = ROWS * COLS + len(PIECES) + 16 + 6


def normalize_board(raw_board: Any) -> np.ndarray:
    """Convert browser render values and numeric boards to occupancy values."""
    raw = np.asarray(raw_board, dtype=object)
    if raw.shape != (ROWS, COLS):
        raise ValueError(f"board must be {ROWS}x{COLS}")
    empty_values = (None, False, 0, "", "0")
    values = (0 if cell in empty_values else 1 for cell in raw.flat)
    return np.fromiter(values, dtype=np.int8, count=ROWS * COLS).reshape(ROWS, COLS)


def encode_state(message: dict[str, Any]) -> np.ndarray:
    board = normalize_board(message["board"]).astype(np.float32).reshape(-1)

    piece = np.zeros(len(PIECES), dtype=np.float32)
    piece_data = message.get("piece", {})
    key = piece_data.get("key")
    if key in PIECES:
        piece[PIECES.index(key)] = 1.0

    piece_shape = np.zeros((4, 4), dtype=np.float32)
    raw_shape = np.asarray(piece_data.get("shape", []), dtype=np.float32)
    if raw_shape.ndim == 2:
        height, width = raw_shape.shape
        piece_shape[: min(height, 4), : min(width, 4)] = raw_shape[:4, :4]

    features = message.get("features", {})
    extra = np.asarray(
        [
            float(features.get("max_height", 0)) / ROWS,
            float(features.get("holes", 0)) / (ROWS * COLS),
            float(features.get("bumpiness", 0)) / (ROWS * COLS),
            float(message.get("lines", 0)) / 100.0,
            float(piece_data.get("x", 0)) / COLS,
            float(piece_data.get("y", 0)) / ROWS,
        ],
        dtype=np.float32,
    )
    return np.concatenate((board, piece, piece_shape.reshape(-1), extra))


def legal_action_mask(message: dict[str, Any]) -> np.ndarray:
    board = normalize_board(message["board"])
    piece = message.get("piece", {})
    shape = np.asarray(piece.get("shape", []), dtype=np.int8)
    x, y = int(piece.get("x", 0)), int(piece.get("y", 0))

    def valid(candidate: np.ndarray, px: int, py: int) -> bool:
        for row, col in np.argwhere(candidate != 0):
            board_row, board_col = py + int(row), px + int(col)
            if not (0 <= board_row < ROWS and 0 <= board_col < COLS):
                return False
            if board[board_row, board_col] != 0:
                return False
        return True

    if shape.ndim != 2:
        raise ValueError("invalid piece shape")
    rotated = np.rot90(shape, k=-1)
    return np.asarray(
        [valid(shape, x - 1, y), valid(shape, x + 1, y), valid(rotated, x, y), True, True],
        dtype=np.bool_,
    )
