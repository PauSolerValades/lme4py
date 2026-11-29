# idealab rate limits: measurement, for an admin report

Model used by worker agents: `idealab-work/DeepSeek-V4.1-Flash` (LiteLLM gateway in front;
error text names "DeepSeek-V4.1-Flash … in swedencentral", HTTP 429 `litellm.RateLimitError`,
"have exceeded token rate limit"). Measured 2026-11-29, Track Y2 (glmer driver: reads lme4
C++/R source, writes Python + R fixture scripts).

## Measured

- Retry log (supervisor, one run, backoff 2→15 min): attempts at **11:41:37, 11:44:02,
  11:49:35, 11:59:13, 12:16:03**. Gaps between attempts: 145 s, 333 s, 578 s, 1010 s — every
  attempt still got 429, so the window stayed exhausted for **>20 minutes continuously**.
- Agent activity in the same run: of a 37-minute window, events flowed for **8 min (21 %)**,
  silence **29 min (79 %)** in 5 stalls.
- Contrast: earlier tracks on anthropic/claude-opus ran for hours with no throttle.
- Multi-track load: with 2–3 DeepSeek workers this happens constantly; the same 429 text.
- Not measurable from our side: the token quota and window (per minute? per hour?) and how much
  of it we consume. We do not know whether the limit is per account, per deployment or per
  region (`swedencentral`).

## What we changed on our side

Backoff first retry 30 s, doubling, capped at 3 min (was 60 s → 15 min), and the worker keeps its
session, so a cleared window is used within ≤3 min. This does not create quota; it only reduces
our own dead time.

## What we would like to know / ask

1. The quota: tokens (or requests) per time window for `DeepSeek-V4.1-Flash`, and whether it is
   per account / deployment / region.
2. Whether it can be raised, or a second deployment (another region) added.
3. Whether a different DeepSeek model on the gateway has a larger quota
   (`deepseek/deepseek-v4-pro` and `deepseek/deepseek-flash` are also configured).
4. If the limit cannot move: we fall back to Claude for long tracks (costs more).
