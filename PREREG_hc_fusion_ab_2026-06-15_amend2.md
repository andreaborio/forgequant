# AMENDMENT 2 to PREREG_hc_fusion_ab (2026-06-15)

Amends PREREG_hc_fusion_ab_2026-06-15.md (sha256 3297f5f8...) and amend1. Written before
the controlled re-run.

## Why the full-model t/s A/B failed (runs 1 and 2)

Both runs were confounded by uncontrolled SSD streaming: A_baseline legs paged from SSD
(ssd 2.5-3.2 GB/s) while B/C legs stayed warm (ssd <12 MB/s), and the pattern did NOT
replicate (A_r2 was warm in run 1, cold in run 2). Code check shows this CANNOT be the
HC-fusion flag:
- Managed expert cache is identical for all configs: every leg log prints
  "cache budget 36.00 GiB / 6.75 MiB per expert = 5461 experts" (40GB capped to keep
  buffers lockable/wired). Set purely from the byte budget (ds4_ssd.c:96), not from config.
- The only config-A-specific extra call, metal_graph_check_hc_norm_fusion (ds4.c:14104),
  is gated by DS4_METAL_HC_NORM_FUSION_CHECK (ds4.c:13006), default off -> returns
  immediately, does nothing.
- Fused and unfused paths produce the same persistent tensors (attn_cur, attn_norm).
Conclusion: the streaming differences are OS memory-pressure noise (the 8 diverse coding
prompts have a working set > 5461 experts, so ~6% miss, and whether misses hit the OS page
cache varied run to run). This noise swamps any HC-fusion compute effect. Full-model t/s
is the wrong instrument.

## Controlled design (this run)

Eliminate streaming as a variable so t/s reflects pure compute:
- Single SHORT, fixed prompt, greedy (temperature 0). Its working set is far below the
  5461-expert locked cache, so after warmup hit-rate -> ~1.0 and ssd_read -> ~0 for EVERY
  config. Greedy + same prompt -> identical token stream -> identical experts across legs.
- Heavy warmup (N_WARM=6 reps of the prompt) to load+lock the working set before measuring.
- Configs A/B/C as before, interleaved x2.

VALIDATION (must pass or the run is void): ssd_read_MBps must be near 0 (< ~50) in ALL
measured legs. If any leg still streams, the result is still confounded and is discarded.

CORRECTNESS (free with greedy): capture each leg's completion text and hash it. A_baseline
(fused) vs B/C (reference) outputs must be byte-identical; if they differ, disabling the
fusion changes results and is NOT a free win.

## Decision rule (compute, now that streaming is controlled)

delta_HC = 1 - ts_B/ts_A on the warm/no-stream legs.
- delta_HC <= 0.03  -> fused vs unfused compute is a wash; the earlier "fusion off faster"
  was pure streaming noise; no lever; STOP.
- delta_HC >= ~0.10 AND outputs byte-identical -> the default fused HC kernel is a real
  batch=1 compute pessimization; disabling it (env flag, zero source change) is a genuine
  decode-t/s win. Then propose defaulting it off for batch=1 decode (with antirez).
- between -> real but small; report and let antirez weigh it.
If outputs are NOT identical in any case, the flag is not a safe free win; report and stop.

Script: expert_profile/sweep/hc_fusion_compute_ab.py.
