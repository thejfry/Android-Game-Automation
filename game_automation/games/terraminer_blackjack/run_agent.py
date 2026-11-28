"""Run Terraminer blackjack automation on a connected Android device."""

import argparse
import logging
import time

from game_automation.core.device import MyPhone
from game_automation.core.frame_stream import FrameStream
from game_automation.core.tap_executor import TapExecutor

from .agent import TerraminerBlackjackAgent
from .perception import BlackjackBoardNotDetectedError, BlackjackPerception


def main():
    parser = argparse.ArgumentParser(
        description="Play Terraminer blackjack hands continuously."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read the current hand and report the recommended action without tapping.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    phone = MyPhone()
    phone.connect_device()
    stream = FrameStream(max_queue=1, device=phone.device)
    perception = BlackjackPerception()
    agent = TerraminerBlackjackAgent(
        TapExecutor(phone),
        dry_run=args.dry_run,
    )

    no_hand_since = None
    try:
        stream.start()
        while not agent.finished:
            frame = stream.get_latest_frame()
            if frame is None:
                time.sleep(0.01)
                continue
            try:
                observation = perception.process(frame)
            except BlackjackBoardNotDetectedError as error:
                if not agent.has_acted:
                    raise
                agent.note_unreadable_transition()
                if no_hand_since is None:
                    no_hand_since = time.monotonic()
                else:
                    timeout = (
                        agent.shuffle_wait_seconds
                        if agent.awaiting_shuffle
                        else agent.result_timeout_seconds
                        if agent.awaiting_deal or agent.awaiting_result
                        else 15.0
                    )
                    if time.monotonic() - no_hand_since >= timeout:
                        if agent.awaiting_shuffle:
                            logging.warning(
                                "No new blackjack board appeared within four minutes; "
                                "stopping after the ad wait."
                            )
                        else:
                            logging.warning(
                                "No readable active hand appeared after the previous "
                                "action (%s); stopping without another tap.",
                                error,
                            )
                        break
                continue
            no_hand_since = None
            agent.process(observation)
    except KeyboardInterrupt:
        logging.info("Terraminer blackjack automation interrupted.")
    finally:
        stream.stop()


if __name__ == "__main__":
    main()
