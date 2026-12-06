---
name: agentwars-search-tuning
description: Tune Alpha-Beta, PVS, MCTS, move ordering, evaluation, or agent routing in AgentWars.
---

# AgentWars search tuning

Use this skill when changing search, evaluation, move ordering, rollout policy, or engine selection.

- Capture the current move, completed depth, node or simulation count, and elapsed time on representative positions before tuning.
- Preserve forced wins and defenses first. Check terminal scoring and player-perspective signs before changing positional weights.
- Profile more than one game. Optimize measured hot paths and keep the change local; do not port a subsystem to another language without evidence that it is the bottleneck.
- Keep timeouts safe: return the best fully searched action found so far, and never return an action outside the supplied legal-action list.
- Compare identical seeds, starting positions, budgets, and engine settings. Run each position with both side assignments.
- Report depth, node or rollout rate, latency, W/D/L counts, and any threshold the result failed to meet. Do not claim an improvement the measurements do not show.

This adapts the profile-first principle from [fast-anything](https://github.com/EL4CTEO/fast-anything) and the evidence-backed review approach from [gstack](https://github.com/garrytan/gstack).
