import unittest

import numpy as np

from tetris_core import ACTIONS, COLS, ROWS, PIECES, STATE_SIZE, encode_state, legal_action_mask
from tetris_env import TetrisEnv


class EncodeStateTests(unittest.TestCase):
    def test_state_has_expected_shape_and_piece(self):
        state = encode_state({
            "board": [[0] * COLS for _ in range(ROWS)],
            "piece": {"key": "T"},
            "features": {"max_height": 4, "holes": 2, "bumpiness": 3},
            "lines": 5,
        })
        self.assertEqual(state.shape, (STATE_SIZE,))
        self.assertEqual(state.dtype, np.float32)
        piece_start = ROWS * COLS
        self.assertEqual(state[piece_start + PIECES.index("T")], 1.0)

    def test_invalid_board_is_rejected(self):
        with self.assertRaises(ValueError):
            encode_state({"board": [[0]], "piece": {"key": "I"}})

    def test_browser_color_cells_are_encoded_as_occupied(self):
        board = [[0] * COLS for _ in range(ROWS)]
        board[-1][0] = "#2BBAA5"
        message = {
            "board": board,
            "piece": {"key": "O", "shape": [[1, 1], [1, 1]], "x": 0, "y": 0},
        }

        state = encode_state(message)
        mask = legal_action_mask(message)

        self.assertEqual(state[ROWS * COLS - COLS], 1.0)
        self.assertEqual(mask.shape, (len(ACTIONS),))

    def test_action_mask_blocks_wall_collision(self):
        message = {
            "board": [[0] * COLS for _ in range(ROWS)],
            "piece": {"key": "O", "shape": [[1, 1], [1, 1]], "x": 0, "y": 0},
        }
        mask = legal_action_mask(message)
        self.assertFalse(mask[ACTIONS.index("left")])
        self.assertTrue(mask[ACTIONS.index("right")])
        self.assertTrue(mask[ACTIONS.index("hard_drop")])


class TetrisEnvTests(unittest.TestCase):
    def test_seed_is_reproducible(self):
        first, second = TetrisEnv(7), TetrisEnv(7)
        self.assertTrue(np.array_equal(first.state(), second.state()))

    def test_hard_drop_locks_and_spawns_piece(self):
        env = TetrisEnv(1)
        expected_next_key = env.next_piece["key"]
        _, reward, done, _ = env.step(ACTIONS.index("hard_drop"))
        self.assertFalse(done)
        self.assertGreater(np.count_nonzero(env.board), 0)
        self.assertEqual(env.piece["key"], expected_next_key)
        self.assertIsInstance(reward, float)

    def test_hard_drop_charges_step_and_board_shape_penalties(self):
        env = TetrisEnv(1)
        env.piece = {
            "key": "O",
            "shape": np.asarray([[1, 1], [1, 1]], dtype=np.int8),
            "x": 3,
            "y": 0,
        }

        _, reward, done, _ = env.step(ACTIONS.index("hard_drop"))

        self.assertFalse(done)
        self.assertAlmostEqual(reward, -0.61)

    def test_line_clear_updates_score_and_reward(self):
        env = TetrisEnv(3)
        env.board[-1, :8] = 1
        env.piece = {
            "key": "O",
            "shape": np.asarray([[1, 1], [1, 1]], dtype=np.int8),
            "x": 8,
            "y": ROWS - 2,
        }
        _, reward, done, info = env.step(ACTIONS.index("hard_drop"))
        self.assertFalse(done)
        self.assertEqual(info["cleared"], 1)
        self.assertEqual(info["score"], 100)
        self.assertEqual(info["lines"], 1)
        self.assertGreater(reward, 0)


if __name__ == "__main__":
    unittest.main()
