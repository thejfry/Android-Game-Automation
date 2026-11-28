"""Act on the current Terraminer blackjack hand."""

import logging
import random
import time

from game_automation.core.tap_executor import TapExecutor

from .perception import (
    BlackjackObservation,
    DealAgainObservation,
    ShuffleAndDealObservation,
)
from .solver import Action, BlackjackSolver

logger = logging.getLogger(__name__)

MIN_THINK_TIME_SECONDS = 2.0
MAX_THINK_TIME_SECONDS = 8.0


class TerraminerBlackjackAgent:
    def __init__(
        self,
        tap_executor: TapExecutor,
        *,
        dry_run: bool = False,
        settle_seconds: float = 6.0,
        result_timeout_seconds: float = 30.0,
    ):
        if settle_seconds <= 0:
            raise ValueError("Settle timeout must be positive.")
        if result_timeout_seconds <= 0:
            raise ValueError("Result timeout must be positive.")
        self.tap_executor = tap_executor
        self.dry_run = dry_run
        self.settle_seconds = settle_seconds
        self.result_timeout_seconds = result_timeout_seconds
        self.solver = BlackjackSolver()
        self.finished = False
        self._last_fingerprint: (
            tuple[tuple[int, ...], int, tuple[int, int, int, int]] | None
        ) = None
        self._awaiting_since: float | None = None
        self._hands_remaining = 1
        self._awaiting_deal = False
        self._awaiting_result = False
        self._awaiting_shuffle = False
        self._awaiting_deal_fingerprint: bytes | None = None
        self._deal_again_transition_seen = False
        self.shuffle_wait_seconds = 240.0

    @property
    def has_acted(self) -> bool:
        return (
            self._last_fingerprint is not None
            or self._awaiting_deal
            or self._awaiting_shuffle
        )

    @property
    def awaiting_deal(self) -> bool:
        return self._awaiting_deal

    @property
    def awaiting_result(self) -> bool:
        return self._awaiting_result

    @property
    def awaiting_shuffle(self) -> bool:
        return self._awaiting_shuffle

    def note_unreadable_transition(self) -> None:
        if self._awaiting_deal:
            self._deal_again_transition_seen = True

    def process(
        self,
        observation: (
            BlackjackObservation | DealAgainObservation | ShuffleAndDealObservation
        ),
    ) -> Action | None:
        if self.finished:
            return None
        if isinstance(observation, ShuffleAndDealObservation):
            if self._awaiting_deal:
                if (
                    self._awaiting_since is not None
                    and time.monotonic() - self._awaiting_since
                    > self.result_timeout_seconds
                ):
                    logger.warning(
                        "The blackjack board did not appear within %.1f seconds "
                        "after Deal again; stopping.",
                        self.result_timeout_seconds,
                    )
                    self.finished = True
                return None
            if not self._awaiting_shuffle:
                if self.dry_run:
                    logger.info(
                        "Shuffle & deal detected; dry run will not tap or wait."
                    )
                    self.finished = True
                    return None
                self._awaiting_shuffle = True
                self._awaiting_deal = False
                self._awaiting_result = False
                self._awaiting_since = time.monotonic()
                logger.info(
                    "Shuffle & deal detected. Leaving it for you and waiting up to "
                    "%.0f minutes for the post-ad Deal again screen.",
                    self.shuffle_wait_seconds / 60,
                )
            elif (
                self._awaiting_since is not None
                and time.monotonic() - self._awaiting_since
                >= self.shuffle_wait_seconds
            ):
                logger.warning(
                    "No new blackjack board appeared within %.0f minutes; stopping.",
                    self.shuffle_wait_seconds / 60,
                )
                self.finished = True
            return None

        if self._awaiting_shuffle:
            if isinstance(observation, DealAgainObservation):
                logger.info(
                    "The post-ad Deal again screen is ready; tapping it to continue."
                )
                self._awaiting_shuffle = False
                return self._tap_deal_again(observation)
            if not isinstance(observation, BlackjackObservation):
                if (
                    self._awaiting_since is not None
                    and time.monotonic() - self._awaiting_since
                    >= self.shuffle_wait_seconds
                ):
                    logger.warning(
                        "No post-ad Deal again screen or blackjack board appeared "
                        "within %.0f minutes; stopping.",
                        self.shuffle_wait_seconds / 60,
                    )
                    self.finished = True
                return None
            self._awaiting_shuffle = False
            self._awaiting_deal = False
            self._awaiting_result = False
            self._last_fingerprint = None
            self._awaiting_since = None
            self._awaiting_deal_fingerprint = None
            self._deal_again_transition_seen = False
            self._hands_remaining = 1
            logger.info("The next blackjack board is ready.")

        if isinstance(observation, DealAgainObservation):
            if self._awaiting_deal:
                fingerprint_changed = (
                    self._awaiting_deal_fingerprint is not None
                    and observation.screen_fingerprint is not None
                    and self._deal_again_screen_changed(
                        self._awaiting_deal_fingerprint,
                        observation.screen_fingerprint,
                    )
                )
                if self._deal_again_transition_seen or fingerprint_changed:
                    logger.info(
                        "A new hand has already completed; tapping Deal again "
                        "to continue."
                    )
                    return self._tap_deal_again(observation)
                if (
                    self._awaiting_since is not None
                    and time.monotonic() - self._awaiting_since
                    > self.result_timeout_seconds
                ):
                    logger.warning(
                        "The Deal again control remained visible after %.1f seconds; "
                        "stopping without another tap.",
                        self.result_timeout_seconds,
                    )
                    self.finished = True
                return None
            logger.info("A completed hand is ready to deal again.")
            if self.dry_run:
                logger.info("Dry run: no Deal again tap sent.")
                self.finished = True
                return Action.DEAL_AGAIN
            return self._tap_deal_again(observation)

        if self._awaiting_deal:
            self._awaiting_deal = False
            self._awaiting_result = False
            self._last_fingerprint = None
            self._awaiting_since = None
            self._awaiting_deal_fingerprint = None
            self._deal_again_transition_seen = False
            self._hands_remaining = 1
            logger.info("The next blackjack hand has been dealt.")

        fingerprint = observation.fingerprint
        if fingerprint == self._last_fingerprint:
            if (
                self._awaiting_since is not None
                and time.monotonic() - self._awaiting_since > self.settle_seconds
            ):
                if self._awaiting_result:
                    if (
                        time.monotonic() - self._awaiting_since
                        > self.result_timeout_seconds
                    ):
                        logger.warning(
                            "No completed-hand screen appeared within %.1f seconds; "
                            "stopping.",
                            self.result_timeout_seconds,
                        )
                        self.finished = True
                else:
                    raise RuntimeError(
                        "The blackjack hand did not change after the last action. "
                        "Check the table and device connection before continuing."
                    )
            return None

        if self._last_fingerprint is not None:
            previous_cards = self._last_fingerprint[0]
            if self.solver.hand_value(previous_cards)[0] > 21:
                self._hands_remaining = max(0, self._hands_remaining - 1)
                if self._hands_remaining == 0:
                    self._awaiting_result = True
                    return None

        if self.solver.hand_value(observation.player_cards)[0] > 21:
            logger.info("The active player hand is bust; waiting for the table to advance.")
            self._last_fingerprint = fingerprint
            self._awaiting_since = time.monotonic()
            if self._hands_remaining <= 1:
                self._awaiting_result = True
                logger.info("Waiting for the completed-hand screen.")
            return None

        action = self.solver.decide(
            observation.player_cards,
            observation.dealer_upcard,
            can_double=observation.can_double,
            can_split=observation.can_split,
        )
        logger.info(
            "Player %s vs dealer %s: %s.",
            observation.player_cards,
            observation.dealer_upcard,
            action.value,
        )
        if self.dry_run:
            self.finished = True
            return action

        think_time = random.uniform(
            MIN_THINK_TIME_SECONDS,
            MAX_THINK_TIME_SECONDS,
        )
        logger.info("Thinking for %.1f seconds before %s.", think_time, action.value)
        time.sleep(think_time)

        point = self._button_point(action, observation.frame_size)
        self.tap_executor.tap_point(
            point,
            observation.frame_size,
            description=f"blackjack {action.value}",
        )
        self._last_fingerprint = fingerprint
        self._awaiting_since = time.monotonic()

        if action is Action.SPLIT:
            self._hands_remaining += 1
        elif action in (Action.STAND, Action.DOUBLE):
            self._hands_remaining -= 1
            if self._hands_remaining == 0:
                self._awaiting_result = True
                logger.info("Waiting for the completed-hand screen.")
            else:
                logger.info("Waiting for the next split hand to become active.")
        return action

    def _tap_deal_again(self, observation: DealAgainObservation) -> Action:
        self.tap_executor.tap_point(
            self._deal_again_point(observation.frame_size),
            observation.frame_size,
            description="blackjack deal again",
        )
        self._awaiting_deal = True
        self._awaiting_result = False
        self._awaiting_since = time.monotonic()
        self._awaiting_deal_fingerprint = observation.screen_fingerprint
        self._deal_again_transition_seen = False
        return Action.DEAL_AGAIN

    @staticmethod
    def _deal_again_screen_changed(previous: bytes, current: bytes) -> bool:
        if len(previous) != len(current):
            return True
        changed_pixels = sum(
            abs(previous_pixel - current_pixel) >= 2
            for previous_pixel, current_pixel in zip(previous, current)
        )
        return changed_pixels >= max(1, len(previous) // 100)

    @staticmethod
    def _button_point(action: Action, frame_size: tuple[int, int]) -> tuple[float, float]:
        centers = {
            Action.HIT: (0.365, 0.895),
            Action.STAND: (0.468, 0.895),
            Action.DOUBLE: (0.576, 0.895),
            Action.SPLIT: (0.684, 0.895),
        }
        width, height = frame_size
        x, y = centers[action]
        return x * width, y * height

    @staticmethod
    def _deal_again_point(frame_size: tuple[int, int]) -> tuple[float, float]:
        width, height = frame_size
        return 0.727 * width, 0.899 * height
