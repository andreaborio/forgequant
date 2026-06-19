# AMENDMENT 1 to PREREG_hc_fusion_ab (2026-06-15)

Amends PREREG_hc_fusion_ab_2026-06-15.md (original sha256 3297f5f8dbd40d14bcaf35bd33705ddab2676c7d89705e9736c301782281217e),
which remains unchanged and locked. This amendment is written before the corrected
re-run, after an aborted first run revealed a confound.

## What the aborted run showed (4 of 6 legs, then paused)

- A_baseline r1: 15.015 t/s, ssd_read 3347.7 MB/s  (COLD: streamed experts from SSD)
- A_baseline r2: 14.312 t/s, ssd_read ~12 MB/s     (warm)
- B_no_hc_pre_fusion r1: 18.288 t/s, ssd_read ~12  (warm)
- C_no_all_fusions r1:   17.338 t/s, ssd_read ~12  (warm)

## Confound found

Only the very first measured leg ran with a cold OS page cache (model-file pages not
yet resident), streaming at 3.3 GB/s; every later leg ran warm (~12 MB/s) because the
file-backed page cache persists across the per-leg ds4-server restarts. Because the
interleave order starts with A, A's ts_mean_all averages one cold + one warm leg while
B and C average warm-only legs. This biases A downward and Delta_HC = 1 - B/A downward
(toward "fusion-off looks faster") for a reason unrelated to the flag.

Note the warm-vs-warm pair that IS clean (A_r2 14.31 vs B_r1 18.29, both ~12 MB/s ssd)
still shows fusion-off ~22% faster, and A_r2 warm (14.31) is actually slightly SLOWER
than A_r1 cold (15.02), so cold-start does NOT explain B's advantage. The signal looks
real, but the registered verdict metric (ts_mean_all) is contaminated and the run was
incomplete (B r2 never recorded). Hence a corrected, complete re-run.

## Fix (this is the only methodology change; hypothesis + decision rule unchanged)

Add a global cache-warmup pass before the interleaved measured legs: launch one
default-config ds4-server, run the full prompt set once to pull the working-set experts
into the OS page cache, kill it, then run the existing [A,B,C] x2 interleave. All six
measured legs now start warm, so ts_mean_all is comparable across configs and the
original decision rule (Delta_HC < 0.03 artifact / >= 0.30 real-and-fused / between ->
build timestamp profiler; plus the now-observed possibility Delta_HC < 0 meaning the
default fusion is a batch=1 pessimization) applies cleanly.

Everything else (GGUF, cache 40GB, profiler OFF, N_WARM=4/N_MEAS=4, steady-state gen>50,
configs A/B/C) is unchanged. Script: expert_profile/sweep/hc_fusion_ab.py.

## Follow-ups (only if the corrected run confirms Delta_HC clearly negative)

1. Isolate which flag drives it: DS4_METAL_DISABLE_HC_FUSION alone vs
   DS4_METAL_DISABLE_HC_NORM_FUSION alone vs both.
2. Correctness: confirm the reference (unfused) path is logit-equivalent to the fused
   path at several context sizes (it is the engine's own fallback, but verify, not assume).
