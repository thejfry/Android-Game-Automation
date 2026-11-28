# Terraminer Blackjack

Start a hand on the connected Android device, then run from the project root:

```powershell
python -m game_automation.games.terraminer_blackjack.run_agent
```

The agent reads the highlighted player hand and dealer upcard, then follows
multi-deck basic strategy assuming the dealer stands on soft 17 and doubling
after a split is allowed. It supports Hit, Stand, Double, and Split when the
corresponding table action is available. After a split, it continues with the
highlighted active hand. When the result screen presents **Deal again**, the
agent taps it and continues with the next hand until interrupted.
This also handles a natural blackjack, which goes directly to the result screen
without showing action buttons, including when a new hand immediately results
in another blackjack.
Every tenth hand may show **Shuffle & deal** instead. The agent leaves that
button untouched and waits up to four minutes for you to clear the ad. When the
post-ad **Deal again** screen appears, the agent taps it once and resumes when
the next hand board is ready.

To inspect the recommended first action without sending a tap:

```powershell
python -m game_automation.games.terraminer_blackjack.run_agent --dry-run --log-level DEBUG
```

The table must already be showing a dealt hand. The agent will not place a bet.
If a card or active hand cannot be read with confidence, perception raises an
error and does not send an action. Press Ctrl+C to stop.
