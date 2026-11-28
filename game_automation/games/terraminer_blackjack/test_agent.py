import unittest
from unittest.mock import Mock, patch

from .agent import TerraminerBlackjackAgent
from .perception import (
    BlackjackObservation,
    DealAgainObservation,
    ShuffleAndDealObservation,
)
from .solver import Action


def observation(
    cards: tuple[int, ...],
    *,
    can_double: bool = True,
    can_split: bool = False,
    hand_x: int = 300,
) -> BlackjackObservation:
    return BlackjackObservation(
        player_cards=cards,
        dealer_upcard=10,
        can_double=can_double,
        can_split=can_split,
        frame_size=(720, 323),
        hand_bounds=(hand_x, 150, 88, 96),
    )


class TerraminerBlackjackAgentTests(unittest.TestCase):
    def setUp(self):
        self.sleep_patch = patch(
            "game_automation.games.terraminer_blackjack.agent.time.sleep"
        )
        self.sleep_patch.start()
        self.addCleanup(self.sleep_patch.stop)

    def test_waits_a_random_thinking_interval_before_player_action(self):
        tap_executor = Mock()
        events = []
        tap_executor.tap_point.side_effect = lambda *args, **kwargs: events.append("tap")
        agent = TerraminerBlackjackAgent(tap_executor)

        with (
            patch(
                "game_automation.games.terraminer_blackjack.agent.random.uniform",
                return_value=3.5,
            ) as random_uniform,
            patch(
                "game_automation.games.terraminer_blackjack.agent.time.sleep",
                side_effect=lambda delay: events.append(("sleep", delay)),
            ),
        ):
            self.assertEqual(agent.process(observation((10, 5))), Action.HIT)

        random_uniform.assert_called_once_with(2.0, 8.0)
        self.assertEqual(events, [("sleep", 3.5), "tap"])

    def test_deals_again_when_started_on_a_natural_blackjack_result_screen(self):
        tap_executor = Mock()
        agent = TerraminerBlackjackAgent(tap_executor)
        result_screen = DealAgainObservation((720, 323))

        self.assertFalse(agent.has_acted)
        self.assertEqual(
            agent.process(result_screen),
            Action.DEAL_AGAIN,
        )
        self.assertTrue(agent.awaiting_deal)
        self.assertTrue(agent.has_acted)
        tap_point, frame_size = tap_executor.tap_point.call_args.args
        self.assertAlmostEqual(tap_point[0], 523.44)
        self.assertAlmostEqual(tap_point[1], 290.377)
        self.assertEqual(frame_size, (720, 323))
        self.assertEqual(
            tap_executor.tap_point.call_args.kwargs["description"],
            "blackjack deal again",
        )

        self.assertIsNone(agent.process(result_screen))
        tap_executor.tap_point.assert_called_once()

        self.assertEqual(agent.process(observation((10, 7))), Action.STAND)
        self.assertFalse(agent.awaiting_deal)

    def test_deals_again_when_the_next_hand_is_already_a_blackjack(self):
        tap_executor = Mock()
        agent = TerraminerBlackjackAgent(tap_executor)
        previous_result = DealAgainObservation((720, 323), bytes([4] * 100))
        slightly_noisy_result = DealAgainObservation(
            (720, 323),
            bytes([5] + [4] * 99),
        )
        blackjack_result = DealAgainObservation((720, 323), bytes([9] * 100))

        self.assertEqual(agent.process(previous_result), Action.DEAL_AGAIN)
        self.assertIsNone(agent.process(slightly_noisy_result))
        self.assertEqual(tap_executor.tap_point.call_count, 1)

        self.assertEqual(agent.process(blackjack_result), Action.DEAL_AGAIN)
        self.assertTrue(agent.awaiting_deal)
        self.assertEqual(tap_executor.tap_point.call_count, 2)

        self.assertIsNone(agent.process(blackjack_result))
        self.assertEqual(tap_executor.tap_point.call_count, 2)

    def test_deals_again_after_an_unreadable_hand_transition(self):
        tap_executor = Mock()
        agent = TerraminerBlackjackAgent(tap_executor)
        result_screen = DealAgainObservation((720, 323), bytes([4] * 100))

        self.assertEqual(agent.process(result_screen), Action.DEAL_AGAIN)
        agent.note_unreadable_transition()
        self.assertEqual(agent.process(result_screen), Action.DEAL_AGAIN)
        self.assertEqual(tap_executor.tap_point.call_count, 2)

        self.assertIsNone(agent.process(result_screen))
        self.assertEqual(tap_executor.tap_point.call_count, 2)

    def test_waits_for_shuffle_ad_without_tapping_then_resumes_on_a_board(self):
        tap_executor = Mock()
        agent = TerraminerBlackjackAgent(tap_executor)
        shuffle_screen = ShuffleAndDealObservation((720, 323))

        with patch(
            "game_automation.games.terraminer_blackjack.agent.time.monotonic",
            return_value=100,
        ):
            self.assertIsNone(agent.process(shuffle_screen))
        self.assertTrue(agent.awaiting_shuffle)
        self.assertTrue(agent.has_acted)
        tap_executor.tap_point.assert_not_called()

        with patch(
            "game_automation.games.terraminer_blackjack.agent.time.monotonic",
            return_value=339,
        ):
            self.assertIsNone(agent.process(shuffle_screen))
        self.assertFalse(agent.finished)
        tap_executor.tap_point.assert_not_called()

        self.assertEqual(agent.process(observation((10, 7))), Action.STAND)
        self.assertFalse(agent.awaiting_shuffle)
        tap_executor.tap_point.assert_called_once()

    def test_taps_post_ad_deal_again_once_then_resumes_on_a_board(self):
        tap_executor = Mock()
        agent = TerraminerBlackjackAgent(tap_executor)
        shuffle_screen = ShuffleAndDealObservation((720, 323))
        deal_again_screen = DealAgainObservation((720, 323))

        with patch(
            "game_automation.games.terraminer_blackjack.agent.time.monotonic",
            return_value=100,
        ):
            self.assertIsNone(agent.process(shuffle_screen))
        tap_executor.tap_point.assert_not_called()

        with patch(
            "game_automation.games.terraminer_blackjack.agent.time.monotonic",
            return_value=110,
        ):
            self.assertEqual(agent.process(deal_again_screen), Action.DEAL_AGAIN)
            self.assertFalse(agent.awaiting_shuffle)
            self.assertTrue(agent.awaiting_deal)

            self.assertIsNone(agent.process(deal_again_screen))
            self.assertEqual(tap_executor.tap_point.call_count, 1)
            self.assertEqual(
                tap_executor.tap_point.call_args.kwargs["description"],
                "blackjack deal again",
            )
            self.assertIsNone(agent.process(shuffle_screen))
            self.assertFalse(agent.awaiting_shuffle)
            self.assertTrue(agent.awaiting_deal)
            self.assertEqual(tap_executor.tap_point.call_count, 1)

            self.assertEqual(agent.process(observation((10, 7))), Action.STAND)
            self.assertFalse(agent.awaiting_deal)
            self.assertEqual(tap_executor.tap_point.call_count, 2)

    def test_stops_gracefully_if_board_does_not_appear_after_post_ad_deal_again(self):
        tap_executor = Mock()
        agent = TerraminerBlackjackAgent(tap_executor, result_timeout_seconds=1)
        deal_again_screen = DealAgainObservation((720, 323))

        with patch(
            "game_automation.games.terraminer_blackjack.agent.time.monotonic",
            return_value=100,
        ):
            agent.process(ShuffleAndDealObservation((720, 323)))
            agent.process(deal_again_screen)

        with patch(
            "game_automation.games.terraminer_blackjack.agent.time.monotonic",
            return_value=102,
        ):
            self.assertIsNone(agent.process(deal_again_screen))

        self.assertTrue(agent.finished)
        self.assertEqual(tap_executor.tap_point.call_count, 1)

    def test_stops_gracefully_when_shuffle_wait_reaches_four_minutes(self):
        agent = TerraminerBlackjackAgent(Mock())
        shuffle_screen = ShuffleAndDealObservation((720, 323))

        with patch(
            "game_automation.games.terraminer_blackjack.agent.time.monotonic",
            return_value=100,
        ):
            agent.process(shuffle_screen)
        with patch(
            "game_automation.games.terraminer_blackjack.agent.time.monotonic",
            return_value=340,
        ):
            agent.process(shuffle_screen)

        self.assertTrue(agent.finished)

    def test_waits_for_a_changed_hand_before_tapping_again(self):
        tap_executor = Mock()
        agent = TerraminerBlackjackAgent(tap_executor)
        first_hand = observation((10, 5))

        self.assertEqual(agent.process(first_hand), Action.HIT)
        self.assertIsNone(agent.process(first_hand))
        self.assertEqual(tap_executor.tap_point.call_count, 1)

        with patch(
            "game_automation.games.terraminer_blackjack.agent.time.monotonic",
            return_value=93,
        ):
            self.assertEqual(agent.process(observation((10, 5, 2))), Action.STAND)
        self.assertFalse(agent.finished)
        self.assertTrue(agent.awaiting_result)
        self.assertEqual(tap_executor.tap_point.call_count, 2)
        with patch(
            "game_automation.games.terraminer_blackjack.agent.time.monotonic",
            return_value=100,
        ):
            self.assertIsNone(agent.process(observation((10, 5, 2))))
        self.assertFalse(agent.finished)

    def test_deals_again_once_and_resets_for_the_next_hand(self):
        tap_executor = Mock()
        agent = TerraminerBlackjackAgent(tap_executor)
        first_hand = observation((10, 7))
        self.assertEqual(agent.process(first_hand), Action.STAND)

        result_screen = DealAgainObservation((720, 323))
        self.assertEqual(agent.process(result_screen), Action.DEAL_AGAIN)
        self.assertTrue(agent.awaiting_deal)
        self.assertIsNone(agent.process(result_screen))
        self.assertEqual(tap_executor.tap_point.call_count, 2)

        self.assertEqual(agent.process(first_hand), Action.STAND)
        self.assertFalse(agent.awaiting_deal)
        self.assertTrue(agent.awaiting_result)
        self.assertEqual(tap_executor.tap_point.call_count, 3)

    def test_plays_both_hands_after_a_split(self):
        agent = TerraminerBlackjackAgent(Mock())

        self.assertEqual(
            agent.process(observation((8, 8), can_split=True)),
            Action.SPLIT,
        )
        self.assertEqual(
            agent.process(observation((8, 3), hand_x=230)),
            Action.DOUBLE,
        )
        self.assertFalse(agent.finished)
        self.assertEqual(
            agent.process(observation((8, 9), hand_x=390)),
            Action.STAND,
        )
        self.assertFalse(agent.finished)

    def test_stops_tapping_after_a_bust(self):
        agent = TerraminerBlackjackAgent(Mock())
        self.assertEqual(agent.process(observation((10, 6))), Action.HIT)
        self.assertIsNone(agent.process(observation((10, 6, 8))))
        self.assertFalse(agent.finished)


if __name__ == "__main__":
    unittest.main()
