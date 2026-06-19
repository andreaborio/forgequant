# Live reasoning imatrix capture

Date: 2026-06-18

## Purpose

Capture routed-MoE activation during actual generation in thinking mode, using
benchmark-disjoint local prompts. This complements `mixed_local_prompt.dat`,
which maps prompt-side prefill only.

Analogy:

- `mixed_local_prompt.dat` is a photo at the starting line.
- `mixed_local_live_reasoning.dat` is heart-rate data while the model is
  actually running.

## Inputs

- Model: `DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf`
- Recipe: `mixed-local-live-reasoning`
- Driver: `drive_live_reasoning.py`
- Prompt source: `/Users/chinaski/Beep/ds4-models/mixed_local_prompts.jsonl`
- Prompt selection: deterministic stride 7, limit 12
- Request mode: `model=deepseek-reasoner`, `max_tokens=192`
- Server capture: `--imatrix-out mixed_local_live_reasoning.dat`
- Snapshot cadence: every 4 completed requests, min 2
- SSD streaming expert cache: 30GB

## Run outcome

- Requests: 12 / 12 ok
- Completion tokens: 192 for every request
- Average elapsed time: 29.191 seconds/request
- Server logs confirm every request decoded in `THINKING`
- Finish reason: length while still inside thinking
- Final imatrix: `/Users/chinaski/Beep/ds4-models/mixed_local_live_reasoning.dat`
- Size: 430 MB

Important caveat: this captures the body of thinking. It does not capture
thinking closure or final-answer routing because all requests hit the 192-token
limit before `</think>`.

## Top-layer comparison

### Deprecated benchmark-derived coding imatrix

Top 12:

```text
[37, 30, 34, 41, 42, 31, 36, 29, 39, 38, 35, 32]
```

Top shares:

```text
37 15.13%, 30 12.54%, 34 9.54%, 41 7.74%,
42 6.67%, 31 6.57%, 36 6.55%, 29 5.71%
```

### Mixed local prompt-side imatrix

Top 12:

```text
[30, 37, 34, 42, 36, 39, 31, 29, 41, 38, 35, 32]
```

Top shares:

```text
30 18.04%, 37 15.93%, 34 8.80%, 42 6.67%,
36 6.18%, 39 5.71%, 31 4.99%, 29 4.44%
```

### Mixed local live-thinking imatrix

Top 12:

```text
[30, 37, 34, 36, 42, 39, 31, 29, 35, 41, 26, 40]
```

Top shares:

```text
30 18.23%, 37 16.08%, 34 10.84%, 36 8.78%,
42 6.22%, 39 6.03%, 31 4.05%, 29 3.60%
```

## Interpretation

The old benchmark-derived `coder.dat` was invalid as an evaluation/calibration
foundation, but the hot-band phenomenon was not imaginary. Across benchmark,
prompt-side local work, and live thinking, the same late routed layers dominate.

What changed is the order and confidence:

- layer 30 is consistently strongest outside the benchmark-derived map;
- layer 37 remains very strong;
- layer 34 strengthens in live thinking;
- layer 36 becomes more important in live thinking than in the old coder map;
- layer 41 weakens substantially outside the benchmark-derived map;
- layer 26 appears on the cost-aware Pareto front because it is cache-favorable,
  but its raw energy is much lower than the core 30/37/34/36 band.

## Planner result on live-thinking map

With cache proxy `--cache-n 32`:

- raw/sensitivity six-layer set:

```text
[30, 34, 36, 37, 39, 42]
```

- stream-cost-aware six-layer set:

```text
[26, 30, 34, 36, 37, 39]
```

- four-layer knee:

```text
[30, 34, 36, 37]
```

Do not build these yet as "wins". They are hypotheses from 12 live-thinking
requests. The next clean step is to either:

1. extend live capture with longer generations so thinking closes and final
   answer routing is included; or
2. run a small official-continuation/local-fidelity A/B only as a gate, followed
   by held-out transfer if it survives.

## Decision

The valid research direction is now:

```text
benchmark-derived coder.dat -> deprecated
mixed_local_prompt.dat      -> prompt-side baseline
mixed_local_live_reasoning  -> decode-side thinking baseline
```

Future layer allocation should use the live-thinking map for reasoning claims,
and only use prompt-side data for prompt/prefill claims.

