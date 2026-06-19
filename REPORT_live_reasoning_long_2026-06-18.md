# Long live reasoning imatrix capture

Date: 2026-06-18

## Purpose

Extend the short live-thinking capture with a larger benchmark-disjoint decode
sample before using the activation map for any new layer-allocation decision.

The short run was useful, but it only saw 12 prompts x 192 tokens. This run uses
24 prompts x 512 tokens so the layer map is less likely to be a small-sample
accident.

## Inputs

- Model: `DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf`
- Recipe: `mixed-local-live-reasoning-long`
- Driver: `drive_live_reasoning.py`
- Prompt source: `/Users/chinaski/Beep/ds4-models/mixed_local_prompts.jsonl`
- Prompt selection: deterministic stride 5, limit 24
- Request mode: `model=deepseek-reasoner`, `max_tokens=512`
- Server capture: `--imatrix-out mixed_local_live_reasoning_long.dat`
- Snapshot cadence: every 4 completed requests, min 2
- SSD streaming expert cache: 30GB

## Run Outcome

- Requests: 24 / 24 ok
- Completion tokens: 12,288 total, 512 per request
- Average elapsed time: 55.542 seconds/request
- Min/max elapsed: 50.496 / 63.340 seconds
- Final imatrix: `/Users/chinaski/Beep/ds4-models/mixed_local_live_reasoning_long.dat`
- Final imatrix size: 450,892,607 bytes
- Driver log: `/Users/chinaski/Beep/ds4-models/mixed_local_live_reasoning_long_drive.jsonl`

The API responses did not expose `reasoning_content` in the driver log, but the
server logs show generation in `THINKING` mode. All requests ended by length, so
this still mostly maps the body of thinking rather than the final answer phase.

## Layer Map

Top energy/sensitivity band:

```text
30, 37, 34, 36, 42, 39
```

Energy shares from `forgequant.py paths`:

| layer | energy share |
| ---: | ---: |
| 30 | 16.9% |
| 37 | 13.9% |
| 34 | 10.1% |
| 36 | 9.0% |
| 42 | 7.7% |
| 39 | 5.5% |

The top-6 set is the same as the short live capture:

```text
short live capture: [30, 37, 34, 36, 42, 39]
long live capture:  [30, 37, 34, 36, 42, 39]
```

The ordering shifts slightly, but the membership is stable. That is the main
result of this run.

## Streaming-Aware Planner

Using `forge_streaming_alloc.py --cache-n 32` on the long imatrix:

| candidate | layers | sensitivity mass | energy mass | extra miss MB/token |
| --- | --- | ---: | ---: | ---: |
| raw-energy6 | `[30,34,36,37,39,42]` | 56.93% | 63.00% | 81.48 |
| stream-energy6 | `[30,34,36,37,38,42]` | 55.86% | 62.14% | 76.52 |
| stream-energy4 | `[30,34,36,37]` | 44.33% | 49.86% | 48.06 |
| stream-energy3 | `[30,34,37]` | 36.12% | 40.90% | 36.88 |

Interpretation:

- If the objective is maximum quality at a fixed six-layer boost, test
  `[30,34,36,37,39,42]`.
- If the objective is performance per weight, the four-layer knee
  `[30,34,36,37]` is more attractive than six layers.
- The cost-aware six-layer set swaps layer `39` for `38`, saving stream cost
  with almost the same mass, but this should be treated as a secondary branch.

Cache sensitivity sweep:

- `--cache-n 24` keeps the same major frontier: raw hot6
  `[30,34,36,37,39,42]`, stream hot6 `[30,34,36,37,38,42]`, knee4
  `[30,34,36,37]`.
- `--cache-n 48` gives the same sets as `--cache-n 32`.

So the decision is not fragile to this simple cache proxy. What changes is the
estimated miss cost, not the recommended small frontier.

## Decision

The long capture validates the live-thinking hot band. It does not validate a
new build by itself.

Next clean experiment should avoid `mixed-local-iq2` as the parent, because the
same-weight Gate 1 failed. A boost test should either:

1. copy Q4 layers into the original plain 2-bit baseline with all other tensors
   unchanged; or
2. build a new candidate only after pre-registering that all non-boost weight
   changes are part of the tested treatment.
