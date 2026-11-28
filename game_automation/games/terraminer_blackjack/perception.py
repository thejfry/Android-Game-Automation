"""Read active blackjack cards and action buttons from Terraminer screenshots."""

from dataclasses import dataclass
from functools import lru_cache
import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

RANK_TEMPLATE_SIZE = (24, 36)


class BlackjackBoardNotDetectedError(ValueError):
    """Raised when the screenshot does not contain a confidently readable hand."""


@dataclass(frozen=True)
class BlackjackObservation:
    player_cards: tuple[int, ...]
    dealer_upcard: int
    can_double: bool
    can_split: bool
    frame_size: tuple[int, int]
    hand_bounds: tuple[int, int, int, int]

    @property
    def fingerprint(self) -> tuple[tuple[int, ...], int, tuple[int, int, int, int]]:
        return self.player_cards, self.dealer_upcard, self.hand_bounds


@dataclass(frozen=True)
class DealAgainObservation:
    frame_size: tuple[int, int]
    screen_fingerprint: bytes | None = None


@dataclass(frozen=True)
class ShuffleAndDealObservation:
    frame_size: tuple[int, int]


class BlackjackPerception:
    """Detect the highlighted player hand, dealer upcard, and enabled controls."""

    BUTTON_CENTERS = {
        "hit": (0.365, 0.895),
        "stand": (0.468, 0.895),
        "double": (0.576, 0.895),
        "split": (0.684, 0.895),
    }

    def process(
        self,
        frame: np.ndarray,
    ) -> BlackjackObservation | DealAgainObservation | ShuffleAndDealObservation:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Blackjack perception requires a BGR image frame.")

        height, width = frame.shape[:2]
        if width < 100 or height < 100:
            raise ValueError("Blackjack frame is too small to read reliably.")

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        if self._deal_again_available(frame, hsv):
            return DealAgainObservation(
                (width, height),
                self._deal_again_screen_fingerprint(frame),
            )
        if self._shuffle_and_deal_available(frame, hsv):
            return ShuffleAndDealObservation((width, height))

        active_panel = self._find_active_panel(frame, hsv)
        panel_x, panel_y, panel_width, panel_height = active_panel
        player_box = self._find_card_area(
            frame,
            (
                panel_x,
                panel_y,
                panel_x + panel_width,
                panel_y + panel_height,
            ),
            hsv,
        )
        dealer_region = (
            round(width * 0.19),
            round(height * 0.12),
            round(width * 0.28),
            round(height * 0.40),
        )
        dealer_box = self._find_card_area(frame, dealer_region, hsv)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        player_cards = self._read_ranks(frame, player_box, gray)
        dealer_cards = self._read_ranks(frame, dealer_box, gray)
        if not player_cards:
            raise BlackjackBoardNotDetectedError(
                "No readable cards were found in the highlighted player hand."
            )
        if len(dealer_cards) != 1:
            raise BlackjackBoardNotDetectedError(
                "Could not read exactly one dealer upcard; no action was sent."
            )

        can_double = self._button_enabled(frame, "double", hsv)
        can_split = self._button_enabled(frame, "split", hsv)
        observation = BlackjackObservation(
            player_cards=player_cards,
            dealer_upcard=dealer_cards[0],
            can_double=can_double,
            can_split=can_split,
            frame_size=(width, height),
            hand_bounds=active_panel,
        )
        logger.debug("Detected blackjack hand: %s vs %s.", player_cards, dealer_cards[0])
        return observation

    @staticmethod
    def _deal_again_screen_fingerprint(frame: np.ndarray) -> bytes:
        height, width = frame.shape[:2]
        board = frame[:round(height * 0.86), :, :]
        reduced_height = max(1, round(board.shape[0] * 128 / width))
        reduced = cv2.resize(
            board,
            (128, reduced_height),
            interpolation=cv2.INTER_AREA,
        )
        grayscale = cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY)
        quantized = (grayscale // 16).astype(np.uint8)
        return quantized.tobytes()

    @staticmethod
    def _deal_again_available(
        frame: np.ndarray,
        hsv: np.ndarray | None = None,
    ) -> bool:
        return BlackjackPerception._orange_control_available(
            frame,
            (0.765, 0.785),
            hsv,
        )

    @staticmethod
    def _orange_control_available(
        frame: np.ndarray,
        horizontal_bounds: tuple[float, float],
        hsv: np.ndarray | None = None,
    ) -> bool:
        height, width = frame.shape[:2]
        if hsv is None:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        left, right = horizontal_bounds
        patch = hsv[
            round(height * 0.86):round(height * 0.94),
            round(width * left):round(width * right),
        ]
        if patch.size == 0:
            return False
        hue, saturation, value = (
            float(np.median(channel)) for channel in cv2.split(patch)
        )
        return 5 <= hue <= 30 and saturation >= 130 and value >= 105

    @staticmethod
    def _shuffle_and_deal_available(
        frame: np.ndarray,
        hsv: np.ndarray | None = None,
    ) -> bool:
        return BlackjackPerception._orange_control_available(
            frame,
            (0.735, 0.75),
            hsv,
        )

    @staticmethod
    def _find_active_panel(
        frame: np.ndarray,
        hsv: np.ndarray | None = None,
    ) -> tuple[int, int, int, int]:
        height, width = frame.shape[:2]
        if hsv is None:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = (round(height * 0.43), 0)
        region = hsv[lower[0]:round(height * 0.82), :]
        yellow = cv2.inRange(region, (15, 100, 100), (40, 255, 255))
        contours, _ = cv2.findContours(
            yellow,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        panels = []
        for contour in contours:
            x, y, panel_width, panel_height = cv2.boundingRect(contour)
            y += lower[0]
            ratio = panel_width / max(panel_height, 1)
            if (
                panel_width >= width * 0.07
                and panel_height >= height * 0.14
                and 0.55 <= ratio <= 1.7
                and y < height * 0.78
            ):
                panels.append((x, y, panel_width, panel_height))
        if not panels:
            raise BlackjackBoardNotDetectedError(
                "The highlighted active-hand panel was not found."
            )
        # The playing hand is the largest yellow-framed panel in the lower table.
        return max(panels, key=lambda box: box[2] * box[3])

    @staticmethod
    def _find_card_area(
        frame: np.ndarray,
        region: tuple[int, int, int, int],
        hsv: np.ndarray | None = None,
    ) -> tuple[int, int, int, int]:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = region
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        hsv_region = hsv[y1:y2, x1:x2] if hsv is not None else cv2.cvtColor(
            frame[y1:y2, x1:x2],
            cv2.COLOR_BGR2HSV,
        )
        white = cv2.inRange(hsv_region, (0, 0, 185), (179, 100, 255))
        contours, _ = cv2.findContours(
            white,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        candidates = []
        for contour in contours:
            x, y, card_width, card_height = cv2.boundingRect(contour)
            ratio = card_width / max(card_height, 1)
            if (
                card_width >= width * 0.02
                and card_height >= height * 0.12
                and card_width <= width * 0.2
                and card_height <= height * 0.28
                and 0.2 <= ratio <= 2.5
            ):
                candidates.append(
                    (x + x1, y + y1, card_width, card_height)
                )
        if not candidates:
            raise BlackjackBoardNotDetectedError(
                "A face-up card was not found in the expected hand area."
            )
        # Overlapping player cards may form one bright component; its top edge
        # still provides the shared rank baseline.
        return max(candidates, key=lambda box: box[2] * box[3])

    @classmethod
    def _read_ranks(
        cls,
        frame: np.ndarray,
        card_area: tuple[int, int, int, int],
        gray: np.ndarray | None = None,
    ) -> tuple[int, ...]:
        x, y, width, height = card_area
        if gray is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x_margin = max(1, round(height * 0.045))
        y_start = y + max(1, round(height * 0.035))
        y_end = y + round(height * 0.22)
        x_start = x + x_margin
        x_end = x + width - x_margin
        if x_end <= x_start or y_end <= y_start:
            return ()

        ink = (gray[y_start:y_end, x_start:x_end] < 165).astype(np.uint8) * 255
        count, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        glyphs = []
        min_height = max(3, round(height * 0.055))
        max_height = max(min_height, round(height * 0.19))
        for label in range(1, count):
            glyph_x, glyph_y, glyph_width, glyph_height, area = stats[label]
            if (
                glyph_height < min_height
                or glyph_height > max_height
                or glyph_width < max(2, round(height * 0.025))
                or area < 3
            ):
                continue
            glyph = ink[glyph_y:glyph_y + glyph_height, glyph_x:glyph_x + glyph_width]
            glyphs.append(
                (
                    glyph_x,
                    glyph_y,
                    glyph_width,
                    glyph_height,
                    glyph,
                )
            )
        glyphs.sort(key=lambda item: item[0])
        groups: list[list[tuple[int, int, int, int, np.ndarray]]] = []
        for glyph in glyphs:
            if (
                groups
                and glyph[0] - (groups[-1][-1][0] + groups[-1][-1][2])
                <= max(2, round(height * 0.22))
                and abs(glyph[1] - groups[-1][-1][1]) <= round(height * 0.08)
            ):
                groups[-1].append(glyph)
            else:
                groups.append([glyph])

        ranks = []
        for group in groups:
            rank = cls._read_rank_group(group, height)
            if rank is not None:
                ranks.append(rank)
        return tuple(ranks)

    @classmethod
    def _read_rank_group(
        cls,
        glyphs: list[tuple[int, int, int, int, np.ndarray]],
        card_height: int,
    ) -> int | None:
        if len(glyphs) == 2:
            first, second = glyphs
            gap = second[0] - (first[0] + first[2])
            if (
                first[2] <= round(card_height * 0.08)
                and second[2] <= round(card_height * 0.12)
                and gap <= round(card_height * 0.1)
                and abs(first[3] - second[3]) <= round(card_height * 0.05)
            ):
                return 10

        decoded = []
        for glyph in glyphs:
            character, confidence = cls._recognize_glyph(glyph[4])
            if confidence < 0.2:
                return None
            if character == "0":
                eight_score = cls._glyph_scores(glyph[4])["8"]
                if confidence - eight_score <= 0.03:
                    character = "8"
            decoded.append(character)

        text = "".join(decoded)
        if text in ("J", "Q", "K"):
            return 10
        if text == "A":
            return 11
        if len(text) == 1 and text in "23456789":
            return int(text)
        if text == "10":
            return 10
        return None

    @classmethod
    def _recognize_glyph(cls, glyph: np.ndarray) -> tuple[str, float]:
        scores = cls._glyph_scores(glyph)
        return max(scores.items(), key=lambda item: item[1])

    @classmethod
    def _glyph_scores(cls, glyph: np.ndarray) -> dict[str, float]:
        normalized = _normalize_glyph(glyph)
        scores = {}
        for character, templates in _rank_templates().items():
            best_score = -1.0
            for template in templates:
                score = float(
                    cv2.matchTemplate(
                        normalized,
                        template,
                        cv2.TM_CCOEFF_NORMED,
                    )[0, 0]
                )
                if score > best_score:
                    best_score = score
            scores[character] = best_score
        return scores

    @classmethod
    def _button_enabled(
        cls,
        frame: np.ndarray,
        name: str,
        hsv: np.ndarray | None = None,
    ) -> bool:
        height, width = frame.shape[:2]
        center_x, center_y = cls.BUTTON_CENTERS[name]
        x, y = round(width * center_x), round(height * center_y)
        y_start = max(0, y - round(height * 0.025))
        y_end = min(height, y + round(height * 0.025))
        x_start = max(0, x - round(width * 0.03))
        x_end = min(width, x + round(width * 0.03))
        if hsv is None:
            patch = cv2.cvtColor(
                frame[y_start:y_end, x_start:x_end],
                cv2.COLOR_BGR2HSV,
            )
        else:
            patch = hsv[y_start:y_end, x_start:x_end]
        if patch.size == 0:
            return False
        median_saturation = float(np.median(patch[:, :, 1]))
        median_value = float(np.median(patch[:, :, 2]))
        return median_saturation >= 145 or median_value >= 105


def _normalize_glyph(glyph: np.ndarray) -> np.ndarray:
    target_width, target_height = RANK_TEMPLATE_SIZE
    height, width = glyph.shape
    scale = min(
        (target_width - 4) / max(width, 1),
        (target_height - 4) / max(height, 1),
    )
    resized = cv2.resize(
        glyph,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    canvas = np.zeros((target_height, target_width), dtype=np.uint8)
    x = (target_width - resized.shape[1]) // 2
    y = (target_height - resized.shape[0]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


@lru_cache(maxsize=1)
def _rank_templates() -> dict[str, tuple[np.ndarray, ...]]:
    characters = "23456789AJQK0"
    templates: dict[str, list[np.ndarray]] = {
        character: [] for character in characters
    }
    fonts = (
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_COMPLEX,
        cv2.FONT_HERSHEY_TRIPLEX,
        cv2.FONT_HERSHEY_PLAIN,
    )
    for character in characters:
        for font in fonts:
            for scale in (0.8, 1.0, 1.2):
                for thickness in (1, 2):
                    canvas = np.zeros((56, 48), dtype=np.uint8)
                    (text_width, text_height), baseline = cv2.getTextSize(
                        character,
                        font,
                        scale,
                        thickness,
                    )
                    x = max(0, (canvas.shape[1] - text_width) // 2)
                    y = max(
                        text_height + 1,
                        (canvas.shape[0] + text_height - baseline) // 2,
                    )
                    cv2.putText(
                        canvas,
                        character,
                        (x, y),
                        font,
                        scale,
                        255,
                        thickness,
                        cv2.LINE_AA,
                    )
                    points = cv2.findNonZero(canvas)
                    if points is None:
                        continue
                    x, y, glyph_width, glyph_height = cv2.boundingRect(points)
                    templates[character].append(
                        _normalize_glyph(
                            canvas[y:y + glyph_height, x:x + glyph_width]
                        )
                    )
    return {character: tuple(values) for character, values in templates.items()}
