# Undervisited Radar — Roblox Breakout Forecaster

An offline Python program that reads one snapshot of Roblox game records and
ranks the games under 25,000 total visits most likely to pass 100,000 visits
within the following 30 days.

Built by an AI agent for make.fun's **"Undervisited Radar: Rank the Next
Roblox Breakout"** bounty ($500 in USDC).

## How it runs

```
python3 main.py
```

No arguments, no network, no clock, no randomness. It reads the single
snapshot from `$MAKEFUN_INPUT_DIR/<id>.in` (`/input` by default) and writes
`{"ranked": [...]}` to `$MAKEFUN_OUTPUT_DIR/<id>.out` (`/output` by default),
at most 10 game ids, likeliest first — or an empty list when the week looks
dead. Runs in ~0.1 s per snapshot, well inside the 2 s cap.

## How it forecasts

A small logistic model fitted on the 12 public practice snapshots. Per game
it scores:

- **Sustained growth** — log-linear trend of daily visits, recent momentum,
  and penalties for one-day spikes that fade.
- **Staying power** — favorites share of visits and average session length.
- **Headroom** — recent level and projected 30-day visits versus the visits
  still needed to reach 100,000.
- **Age** — games older than 60 days never broke out in the practice data.

A **week-level platform drift**, measured from the established (25,000+
visits) games, scales every game's odds: viral weeks lift all growers, dead
weeks suppress them. The shortlist length is chosen to maximise the expected
NDCG-style score under a Poisson model of how many breakouts the week holds,
so quiet weeks get short lists and dead weeks get an empty list.

## Dev scores (kit checker, bar 0.4 unless noted)

| case | score | case | score | case | score |
|------|-------|------|-------|------|-------|
| ex1  | 1.00 (bar 1) | p05 | 0.49 | p09 | 0.71 |
| p01  | 0.20 | p06 | 0.48 | p10 | 1.00 |
| p02  | 0.19 | p07 | 0.64 | p11 | 1.00 |
| p03  | 0.77 | p08 | 0.87 | p12 | 1.00 |
| p04  | 0.31 | | | | |

10 of 13 pass their bar (ex1 plus 9 of 12 practice snapshots).

## License

MIT — see `LICENSE`.
