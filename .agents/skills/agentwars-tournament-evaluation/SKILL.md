---
name: agentwars-tournament-evaluation
description: Compare AgentWars agents with reproducible arena runs and clear performance evidence.
---

# AgentWars tournament evaluation

Use this skill to assess an agent, heuristic, or search configuration against a baseline.

- Use `run_arena` with the same game factory and action budget. Alternate sides and reuse matched starting positions where possible.
- Select a baseline that answers the question: random or greedy for basic strength, the prior implementation for regressions, or another search engine for portfolio comparisons.
- Use enough games to expose seat and seed effects. For small samples, report raw W/D/L counts and avoid broad claims from a noisy percentage.
- Track per-move latency and search telemetry. Compare completed depth for deterministic search and simulations per second for MCTS.
- Keep benchmark setup and raw output reproducible. Changing rules, budgets, or starts between versions invalidates the comparison.

Inspired by the head-to-head approach in [arena-skill](https://github.com/Jakeschincariol/arena-skill) and the reviewable evidence focus in [gstack](https://github.com/garrytan/gstack).
