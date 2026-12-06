---
name: agentwars-game-adapters
description: Build or change an AgentWars GameState adapter, raw-state parser, or rules implementation.
---

# AgentWars game adapters

Use this skill for game rules, state transitions, legal moves, parsers, and terminal detection in this repository.

- Read `agentwars/core/base.py` and one nearby adapter before changing the contract.
- Keep states immutable. Ensure `state_key()` distinguishes every field that can change future legal moves or outcomes, including the active player and any phase, pass, or repetition counters.
- Reject malformed board dimensions, unsupported player identifiers, and illegal actions at the adapter boundary. Do not guess missing fields when they affect play.
- Keep `apply_action()` and terminal checks small on the search hot path. Cache geometry by board shape when it is reused across states; profile before adding caches.
- Check wins, draws, pass or extra turns, invalid actions, terminal states, and parser inputs. For small state spaces, compare generated states with a simple reference implementation.
- Run the game-specific checks and the full suite when a change affects the shared `GameState` contract.

Inspired by [Agent Skills for Context Engineering](https://github.com/muratcankoylan/Agent-Skills-for-Context-Engineering) and [game-dev agent skills](https://github.com/gamedev-skills/awesome-gamedev-agent-skills): keep task context focused and validate the actual game rules.
