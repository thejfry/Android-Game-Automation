import unittest
from unittest.mock import patch

import cv2
import numpy as np

from .perception import (
    BlackjackObservation,
    BlackjackPerception,
    ShuffleAndDealObservation,
)


class FrameConversionTests(unittest.TestCase):
    def test_process_reuses_converted_frame_across_detectors(self):
        frame = np.zeros((252, 561, 3), dtype=np.uint8)
        active_panel = (220, 120, 100, 100)
        card_box = (230, 130, 40, 60)

        with (
            patch.object(
                BlackjackPerception,
                "_find_active_panel",
                return_value=active_panel,
            ) as find_active_panel,
            patch.object(
                BlackjackPerception,
                "_find_card_area",
                return_value=card_box,
            ) as find_card_area,
            patch.object(
                BlackjackPerception,
                "_read_ranks",
                side_effect=[(10, 6), (10,)],
            ) as read_ranks,
            patch(
                "game_automation.games.terraminer_blackjack.perception.cv2.cvtColor",
                wraps=cv2.cvtColor,
            ) as convert_color,
        ):
            result = BlackjackPerception().process(frame)

        self.assertIsInstance(result, BlackjackObservation)
        self.assertEqual(result.player_cards, (10, 6))
        self.assertEqual(convert_color.call_count, 2)
        self.assertEqual(
            convert_color.call_args_list[0].args[1],
            cv2.COLOR_BGR2HSV,
        )
        self.assertEqual(
            convert_color.call_args_list[1].args[1],
            cv2.COLOR_BGR2GRAY,
        )

        hsv = find_active_panel.call_args.args[1]
        self.assertIs(find_card_area.call_args_list[0].args[2], hsv)
        self.assertIs(find_card_area.call_args_list[1].args[2], hsv)
        gray = read_ranks.call_args_list[0].args[2]
        self.assertIs(read_ranks.call_args_list[1].args[2], gray)


class DealAgainDetectionTests(unittest.TestCase):
    def test_detects_deal_again_button_fill_at_result_screen_location(self):
        frame = np.zeros((419, 928, 3), dtype=np.uint8)
        frame[:, :] = (35, 65, 20)
        hue, saturation, value = 14, 179, 140
        fill = cv2.cvtColor(
            np.uint8([[[hue, saturation, value]]]),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        height, width = frame.shape[:2]
        frame[
            round(height * 0.86):round(height * 0.94),
            round(width * 0.765):round(width * 0.785),
        ] = fill

        self.assertTrue(BlackjackPerception._deal_again_available(frame))

    def test_fingerprints_the_deal_again_board_content(self):
        frame_one = np.zeros((419, 928, 3), dtype=np.uint8)
        frame_one[:, :] = (35, 65, 20)
        frame_two = frame_one.copy()
        cv2.rectangle(frame_two, (360, 180), (520, 300), (255, 255, 255), -1)
        fill = cv2.cvtColor(
            np.uint8([[[14, 179, 140]]]),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        height, width = frame_one.shape[:2]
        for frame in (frame_one, frame_two):
            frame[
                round(height * 0.86):round(height * 0.94),
                round(width * 0.765):round(width * 0.785),
            ] = fill

        first = BlackjackPerception().process(frame_one)
        second = BlackjackPerception().process(frame_two)

        self.assertNotEqual(first.screen_fingerprint, second.screen_fingerprint)

    def test_does_not_mistake_the_empty_gameplay_area_for_deal_again(self):
        frame = np.zeros((419, 928, 3), dtype=np.uint8)
        frame[:, :] = (35, 65, 20)

        self.assertFalse(BlackjackPerception._deal_again_available(frame))


class ShuffleAndDealDetectionTests(unittest.TestCase):
    def test_detects_shuffle_button_without_confusing_deal_again(self):
        frame = np.zeros((415, 928, 3), dtype=np.uint8)
        frame[:, :] = (35, 65, 20)
        fill = cv2.cvtColor(
            np.uint8([[[14, 179, 140]]]),
            cv2.COLOR_HSV2BGR,
        )[0, 0]
        height, width = frame.shape[:2]
        frame[
            round(height * 0.86):round(height * 0.94),
            round(width * 0.735):round(width * 0.75),
        ] = fill

        perception = BlackjackPerception()

        self.assertTrue(perception._shuffle_and_deal_available(frame))
        self.assertFalse(perception._deal_again_available(frame))
        self.assertIsInstance(perception.process(frame), ShuffleAndDealObservation)


class ShiftedHandDetectionTests(unittest.TestCase):
    def test_accepts_wide_overlapped_player_cards_after_a_hit(self):
        frame = np.zeros((252, 561, 3), dtype=np.uint8)
        frame[:, :] = (35, 65, 20)
        cv2.rectangle(frame, (256, 126), (323, 170), (245, 245, 245), -1)

        box = BlackjackPerception._find_card_area(
            frame,
            (247, 122, 333, 195),
        )

        self.assertEqual(box, (256, 126, 68, 45))

    def test_reads_a_small_eight_that_is_ambiguous_with_zero(self):
        glyph = np.array(
            [
                [0, 255, 255, 255],
                [255, 255, 0, 255],
                [0, 255, 255, 0],
                [255, 255, 0, 255],
                [255, 255, 0, 255],
                [0, 255, 255, 0],
            ],
            dtype=np.uint8,
        )

        rank = BlackjackPerception._read_rank_group(
            [(0, 0, 4, 6, glyph)],
            card_height=45,
        )

        self.assertEqual(rank, 8)


if __name__ == "__main__":
    unittest.main()
