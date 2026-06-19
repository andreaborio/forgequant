# Final Report: DS4 / ForgeQuant 2-bit Frontier

Date: 2026-06-19
Scope: local DeepSeek V4 Flash 2-bit research on DS4 + ForgeQuant, focused on performance per model weight, SSD streaming behavior, quantization recipes, and upstream-readiness.

## Executive Verdict

The current frontier experiments did not produce a robust default improvement over the plain 2-bit baseline. A few arms produced promising local signals, especially cache-hit diagnostics, but the speed gains did not generalize across a wider prompt set.

Do not upstream the current hotlist/prefill-seed work as a performance PR. Keep it as local research evidence. The only upstreamable shape right now is narrow instrumentation, not a claimed speed optimization.

## Main Outcomes

### 1. Benchmark-derived coder imatrix is deprecated

The coder `.dat` / imatrix line is considered overfit.

Reason:
- It was built from benchmark-like coding material.
- It was then evaluated on highly overlapping coding benchmarks.
- It improved on those benchmark-shaped tests but did not generalize cleanly elsewhere.

Decision:
- Do not use benchmark-derived coder `.dat` as evidence of real quality.
- Preserve recipes/manifests and reproducibility notes.
- Delete heavyweight derived GGUFs when disk pressure matters.
- Future imatrix work must be calibrated on held-out, mixed, non-benchmark traffic and evaluated on separate held-out tasks.

### 2. Mixed/per-layer quant boosts are not a clean win yet

Per-layer boost recipes and splice loops were useful for fast A/B testing, but they did not reveal a stable accuracy-per-GB breakthrough.

Observed pattern:
- Layer selection saturates quickly.
- Different hot-layer choices move results less than expected.
- Some arms are heavier without clear accuracy compensation.
- Per-expert quantization remains theoretically interesting but is not runtime-ready in DS4 without new kernels and much stronger correctness/performance proof.

Decision:
- Keep `splice` and `--families` tooling for research.
- Do not treat current mixed-layer boosts as production recipes.
- Do not propose per-expert/mixed-family runtime support upstream unless quality gain is large enough to justify new kernels and possible speed cost.

### 3. Static expert hotlists are not enough

The hotlist experiment showed that static popularity is weaker than prompt-adaptive behavior.

Key results from the local report:

| Policy | tok/s | tok/s/GB | Notes |
| --- | ---: | ---: | --- |
| no effective hotlist seed | 4.806 | 0.05542 | hotlist disabled |
| built-in hotlist before prefill | 4.890 | 0.05639 | loaded 4096 experts |
| profile global hotlist | 4.274 | 0.04928 | worse |
| balanced routed/count hotlist | 4.244 | 0.04894 | worse |
| balanced routed/weight hotlist | 4.215 | 0.04860 | worse |

Decision:
- Static profile-derived hotlists are not the breakthrough.
- This aligns with upstream maintainer feedback in antirez/ds4#390: aggregate expert popularity is not proof of useful generation-chain locality.

### 4. Adaptive prefill seed is plausible but not robust

The DS4 prefill seed feature initially looked promising:

| Policy | tok/s | tok/s/GB | Delta |
| --- | ---: | ---: | ---: |
| no hotlist, no prefill seed | 4.121 | 0.04752 | baseline |
| prefill seed K=1 | 4.364 | 0.05033 | +5.90% |
| prefill seed K=4 | 4.353 | 0.05019 | +5.61% |
| prefill seed K=16 | 4.315 | 0.04976 | +4.70% |
| prefill seed K=64 | 4.183 | 0.04823 | +1.49% |

But the 8-prompt replication reversed the conclusion:

| Policy | tok/s | tok/s/GB | Delta vs no-hotlist baseline |
| --- | ---: | ---: | ---: |
| no hotlist, no prefill seed | 4.413 | 0.05089 | baseline |
| no hotlist, prefill seed K=1 | 3.548 | 0.04091 | -19.61% |
| no hotlist, prefill seed K=4 | 3.920 | 0.04520 | -11.18% |
| built-in hotlist before prefill | 4.259 | 0.04911 | -3.50% |
| built-in hotlist + prefill seed K=1 | 4.282 | 0.04938 | -2.97% |
| built-in hotlist + prefill seed K=4 | 4.398 | 0.05072 | -0.35% |

Decision:
- Do not enable current prefill seed by default.
- Keep `built-in hotlist + K=4` as a research hint only.
- The likely missing piece is rolling decode-time adaptation, not a one-shot prefill snapshot.

### 5. Cache diagnostics validate the direction, not the product

Instrumentation showed that `built-in hotlist + K=4` can improve the cache counters:

| Policy | Hits | Misses | Hit rate | Evictions | Miss pread | Pread ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| no hotlist/no seed | 273799 | 19031 | 0.935 | 13570 | 125.45 GiB | 8033.1 |
| built-in + K=4 | 280970 | 18020 | 0.940 | 12559 | 118.78 GiB | 6927.2 |

Interpretation:
- Misses improved by about 5.3%.
- Evictions improved by about 7.5%.
- Pread time improved by about 13.8%.
- Net speed still did not robustly improve.

Decision:
- The mechanism is real enough to keep researching.
- It is not ready as a user-facing speed setting.

## DS4 Local Changes

### `ds4.c`

Added an env-gated research hook:

```text
DS4_METAL_STREAMING_EXPERT_HOTLIST_BEFORE_PREFILL=1
```

Purpose:
- Test whether the existing hotlist seed is ineffective because it normally runs after prefill, when the cache may already exceed the preload target.

Status:
- Useful research hook.
- Not PR-ready.
- Should remain off by default.

### `ds4_server.c`

Added env-gated shutdown diagnostics:

```text
DS4_METAL_MEMORY_REPORT=1
```

Purpose:
- Make server runs print the existing Metal memory/cache report at shutdown.
- Enables cache hit/miss/pread diagnostics for server-based experiments.

Status:
- Potentially upstreamable as a tiny instrumentation PR if split cleanly.
- Should not be bundled with performance claims.

### `gguf-tools/mixed/splice_mixed_expert_layers_gguf.py`

Added:

```text
--families gate,up,down
```

Purpose:
- Let ForgeQuant splice only selected expert tensor families from a donor GGUF.

Status:
- Useful local research tooling.
- Not a DS4 runtime PR candidate.

## Upstream Readiness

Do not open a performance PR for the current cache/hotlist changes.

Reasons:
- Upstream already has route-hotness, decay, prefill seed, and mixed streaming work.
- antirez/ds4#390 explicitly rejects aggregate expert popularity without hard generation-chain evidence.
- antirez/ds4#437 is a much deeper SSD-streaming proposal with OS/cache-level measurements.
- Prior upstream examples show the bar: exact repro, correctness proof, speed numbers, and no vague AI-suggested flags.

Possible upstream-safe work:
- Tiny server instrumentation PR for `DS4_METAL_MEMORY_REPORT`.
- Comment on antirez/ds4#437 with our negative/diagnostic evidence, framed cautiously.

## What To Preserve

Preserve:
- reports and preregistration docs,
- recipes,
- manifests,
- small corpora and profile summaries,
- scripts used to reproduce the experiments,
- imatrix source notes and deprecation decisions.

Prune when disk pressure matters:
- derived `.gguf` files,
- benchmark-overfit `.dat` captures if no longer needed,
- full HF safetensor model shards if they can be re-downloaded and space is tight.

## Next Research Direction

Highest-value next experiments:

1. Rolling decode-time route predictor/cache policy.
   Static popularity and final-prefill snapshots are too brittle. The cache needs to follow route drift during generation.

2. SSD/page-cache strategy inspired by antirez/ds4#437.
   Test memory-management variants, not only expert selection: page cache pressure, `F_NOCACHE`, readahead, and predictable low-RAM behavior.

3. Tool-call and DSML structure metric for 2-bit.
   Before changing imatrix datasets, build a metric for malformed tool calls and separate quantization degradation from inference-graph bugs.

4. Anti-overfit benchmark protocol.
   Any future imatrix/quant claim needs disjoint calibration and evaluation data, random prompt ordering, think/nothink coverage, and correctness checks.

## Final Decision

The campaign was useful because it killed several attractive but weak hypotheses:
- benchmark-shaped coder imatrix,
- static expert hotlists,
- one-shot prefill seed as a default,
- current per-layer boost as a decisive frontier.

The remaining promising path is adaptive runtime behavior: rolling route-aware cache/prefetch plus better SSD memory management. That is the next real frontier.
