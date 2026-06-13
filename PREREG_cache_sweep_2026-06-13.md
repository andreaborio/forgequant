# PRE-REGISTRATION: SSD-cache-size sweep, decode t/s vs K* (no rebuild)

Date 2026-06-13. forgequant, t/s thread. This file is committed and its sha256 recorded
BEFORE any measurement is taken. Purpose: test the mechanism the cost model rests on
(K* -> decode t/s) with independent anchors, non-circularly.

## Background (why this is needed)

The byte-budget cost model was "calibrated" on two points (uniform IQ2 and v2 q4-boost)
by fitting a fixed-compute term so the predicted byte-ratio matched the measured s/task
ratio. That is a fit residual, not a validation. Two further problems with the s/task
anchor: prefill is ~28% of task wall (and the collector perturbs prefill), and boosted
models generate more tokens per task, so s/task conflates bytes/token with tokens/task.

This experiment replaces s/task with the server's own prefill-excluded, token-normalized
decode t/s, and adds independent operating points by sweeping the streaming cache size on
the SAME plain2bit GGUF (no requantize, no rebuild).

## Hypothesis

H1 (mechanism): decode is SSD-bandwidth-bound. Steady-state decode t/s times the modeled
missed-bytes-per-token at the corresponding resident count K* is approximately constant,
equal to the effective SSD read bandwidth.

    decode_t/s(K*) x missed_bytes(K*)  ~=  BW_eff  (constant across cache sizes)

missed_bytes(K*) = sum over 43 layers of 6 x (1 - hit_rate_L(K*)) x bytes_per_expert,
with hit_rate_L(K*) log-interpolated from the per-layer LRU curves in coding_flash.json,
bytes_per_expert = 7.014 MB (w1/w3 iq2_xxs, w2 q2_k). K*(cacheGB) = cacheGB*1000/301.6.

## Locked prediction (anchor: 40GB = measured steady-state 13.67 t/s, from the prior
profiler run server.log, gen>50 chunks). BW_eff = 1.583 GB/s at compute-floor f=0.
f = fraction of base decode time that is fixed compute (unknown; band f=0..0.2).

| cacheGB | K*    | missed MB/tok | pred t/s f=0 | f=0.1 | f=0.2 |
|--------:|------:|--------------:|-------------:|------:|------:|
|      24 |  79.6 |         291.3 |         5.44 |  5.78 |  6.18 |
|      32 | 106.1 |         188.8 |         8.39 |  8.72 |  9.09 |
|      40 | 132.6 |         115.8 |        13.67 | 13.67 | 13.67 (anchor) |
|      48 | 159.2 |          84.2 |        18.81 | 18.13 | 17.49 |

Independent (out-of-sample) points: 24, 32, 48 GB. 40 GB is the in-sample anchor.

## Pass / fail criteria (declared before measuring)

1. MECHANISM PASS if measured (decode_t/s x missed_bytes) stays within +-15% of 1.583
   GB/s across all four cache sizes. FAIL (model wrong) if it trends monotonically or
   varies more than +-25%.
2. CURVE PASS if measured 24/32/48 GB decode t/s each fall inside the [f=0 .. f=0.2] band
   above (a 2-point fit of f and BW_eff to the independent points must give f in [0,0.3]
   and BW_eff within +-15% of 1.583).
3. LEVER readout (not pass/fail): the measured 40->48 GB decode t/s gain quantifies the
   quality-neutral cache-size lever; the cacheGB at which decode t/s stops rising (RAM
   ceiling on this 64GB box) is recorded.

## Measurement protocol (exact)

- GGUF: DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf (sha256
  efc7ed607ff27076...), unchanged. cwd ~/Beep/ds4. Port 8011, -c 16384, --ssd-streaming.
- Profiler OFF (no DS4_EXPERT_PROFILE): it perturbs the prefill path and adds overhead.
- Cache sizes swept ascending: 24, 32, 40, 48 GB (48 last, as it is the RAM-ceiling risk).
- Per cache size: fresh server; warmup = first 8 MIX coding prompts; measurement = next 6
  MIX prompts (same indices across all sizes). max_tokens=200, temperature=0.0, think=False.
- Metric: decode t/s parsed from the server log, measurement requests only, steady-state
  chunks (gen>50) to exclude intra-generation cache warming. Report mean and median.
- memory_pressure logged before/after each leg; abort a leg on critical pressure.
- Full logs to files (never piped to tail). Server death handled, not silently retried.

## Caveats acknowledged up front

- Warmup depth (8 prompts) may not reach the 180-prompt steady-state LRU content; it is
  IDENTICAL across cache sizes, so relative comparison is valid even if absolute hit rate
  differs slightly from the profiler curve.
- This tests t/s only. Accuracy is a separate, later, pre-registered held-out A/B.
- f and BW_eff are not separately identifiable from one point; that is what the 3 new
  points resolve.
