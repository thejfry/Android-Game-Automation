"""Basic-strategy decisions for a standard blackjack hand."""

from enum import Enum


class Action(str, Enum):
    HIT = "hit"
    STAND = "stand"
    DOUBLE = "double"
    SPLIT = "split"
    DEAL_AGAIN = "deal_again"


class BlackjackSolver:
    """Use multi-deck basic strategy with S17 and doubling after splits."""

    @staticmethod
    def hand_value(cards: tuple[int, ...] | list[int]) -> tuple[int, bool]:
        if not cards:
            raise ValueError("A blackjack hand must contain at least one card.")
        if any(card < 2 or card > 11 for card in cards):
            raise ValueError("Card values must be between 2 and 11.")
        total = sum(cards)
        aces = cards.count(11)
        while total > 21 and aces:
            total -= 10
            aces -= 1
        return total, aces > 0

    @classmethod
    def decide(
        cls,
        cards: tuple[int, ...] | list[int],
        dealer_upcard: int,
        *,
        can_double: bool = True,
        can_split: bool = True,
    ) -> Action:
        if not cards:
            raise ValueError("A blackjack hand must contain at least one card.")
        if dealer_upcard < 2 or dealer_upcard > 11:
            raise ValueError("Dealer upcard value must be between 2 and 11.")
        if any(card < 2 or card > 11 for card in cards):
            raise ValueError("Card values must be between 2 and 11.")

        total, soft = cls.hand_value(cards)
        if total > 21:
            raise ValueError("A busted blackjack hand has no player action.")
        if total == 21:
            return Action.STAND

        if len(cards) == 2 and can_split and cards[0] == cards[1]:
            pair = cards[0]
            if pair in (11, 8):
                return Action.SPLIT
            if pair in (2, 3, 7) and dealer_upcard <= 7:
                return Action.SPLIT
            if pair == 4 and dealer_upcard in (5, 6):
                return Action.SPLIT
            if pair == 6 and dealer_upcard <= 6:
                return Action.SPLIT
            if pair == 9 and dealer_upcard in (2, 3, 4, 5, 6, 8, 9):
                return Action.SPLIT

        if soft:
            if total >= 19:
                return Action.STAND
            if total == 18:
                if 3 <= dealer_upcard <= 6 and can_double:
                    return Action.DOUBLE
                return Action.STAND if dealer_upcard in (2, 7, 8) else Action.HIT
            if total == 17 and 3 <= dealer_upcard <= 6 and can_double:
                return Action.DOUBLE
            if total in (15, 16) and 4 <= dealer_upcard <= 6 and can_double:
                return Action.DOUBLE
            if total in (13, 14) and dealer_upcard in (5, 6) and can_double:
                return Action.DOUBLE
            return Action.HIT

        if total >= 17:
            return Action.STAND
        if 13 <= total <= 16:
            return Action.STAND if dealer_upcard <= 6 else Action.HIT
        if total == 12:
            return Action.STAND if 4 <= dealer_upcard <= 6 else Action.HIT
        if total == 11 and dealer_upcard != 11 and can_double:
            return Action.DOUBLE
        if total == 10 and 2 <= dealer_upcard <= 9 and can_double:
            return Action.DOUBLE
        if total == 9 and 3 <= dealer_upcard <= 6 and can_double:
            return Action.DOUBLE
        return Action.HIT
