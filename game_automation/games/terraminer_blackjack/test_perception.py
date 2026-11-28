import unittest

import cv2
import numpy as np

from .perception import BlackjackPerception, ShuffleAndDealObservation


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
