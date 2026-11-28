import unittest

from .solver import Action, BlackjackSolver


class BlackjackSolverTests(unittest.TestCase):
    def test_hand_value_downgrades_aces_as_needed(self):
        self.assertEqual(BlackjackSolver.hand_value((11, 6)), (17, True))
        self.assertEqual(BlackjackSolver.hand_value((11, 6, 10)), (17, False))
        self.assertEqual(BlackjackSolver.hand_value((11, 11, 9)), (21, True))

    def test_uses_hard_total_strategy(self):
        self.assertEqual(BlackjackSolver.decide((10, 6), 10), Action.HIT)
        self.assertEqual(BlackjackSolver.decide((10, 6), 6), Action.STAND)
        self.assertEqual(BlackjackSolver.decide((5, 6), 9), Action.DOUBLE)
        self.assertEqual(
            BlackjackSolver.decide((5, 6), 11, can_double=False),
            Action.HIT,
        )

    def test_uses_soft_total_strategy(self):
        self.assertEqual(BlackjackSolver.decide((11, 7), 6), Action.DOUBLE)
        self.assertEqual(BlackjackSolver.decide((11, 7), 9), Action.HIT)
        self.assertEqual(BlackjackSolver.decide((11, 8), 10), Action.STAND)
        self.assertEqual(BlackjackSolver.decide((11, 6), 3), Action.DOUBLE)
        self.assertEqual(BlackjackSolver.decide((11, 4), 4), Action.DOUBLE)

    def test_splits_basic_strategy_pairs(self):
        self.assertEqual(BlackjackSolver.decide((8, 8), 10), Action.SPLIT)
        self.assertEqual(BlackjackSolver.decide((9, 9), 7), Action.STAND)
        self.assertEqual(
            BlackjackSolver.decide((8, 8), 10, can_split=False),
            Action.HIT,
        )
        self.assertEqual(BlackjackSolver.decide((5, 5), 6), Action.DOUBLE)

    def test_rejects_invalid_cards(self):
        with self.assertRaises(ValueError):
            BlackjackSolver.decide((1, 10), 6)
        with self.assertRaises(ValueError):
            BlackjackSolver.decide((10, 7), 12)
        with self.assertRaises(ValueError):
            BlackjackSolver.decide((10, 7, 5), 6)


if __name__ == "__main__":
    unittest.main()
