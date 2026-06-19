# PRE-REG: HC-pre fusion value A/B on decode t/s (2026-06-15)

Locked before measuring. Question: is the decode-stage profiler's "attn_hc_pre ~45.6%"
a real steady-state cost, or a forced-sync profiling artifact?

## Background (code-verified 2026-06-15, ds4 HEAD 43a0bf5)

1. The HC-pre sublayer is ALREADY fully fused on the default decode path:
   kernel_dsv4_hc_split_weighted_sum_norm4 (metal/dsv4_hc.metal) does HC split +
   internal Sinkhorn loop + weighted-sum + RMSNorm in ONE kernel / ONE command buffer.
   Wired at ds4.c:14084-14116 (fuse_hc_norm), default ON. Kernels date to initial
   release d997b56, not a recent add. So the "fuse the Sinkhorn" lever is already shipped.

2. The decode-stage profiler (DS4_METAL_DECODE_STAGE_PROFILE) commits + drains the GPU
   at EVERY stage boundary: metal_graph_layer_stage_profile_boundary -> ds4_gpu_end_commands
   -> ds4_gpu_finish_command_buffer(cb, 1, ...) (ds4_metal.m:6421), timed with now_sec()
   immediately after the drain. Maintainer comment ds4.c:16445-16448: "intentionally ends
   the current Metal command buffer and waits ... adds synchronization points and changes
   scheduling." So per-stage ms = isolated encode + GPU drain + commit/wait latency, NOT a
   steady-state wall-clock share. A batch=1, one-threadgroup-per-token kernel (HC-pre
   dispatches n_rows64=1 threadgroup, ds4_metal.m:25895) is exactly what such profiling
   over-weights. The forgequant profile_run.py (2026-06-13) that produced 45.6% set ONLY
   DS4_METAL_DECODE_STAGE_PROFILE=1, i.e. fusion was ON: 45.6% is the post-fusion number.

## Hypothesis (falsifiable, registered before data)

H1: The real steady-state value of the HC-pre fusion is SMALL. Disabling it
    (DS4_METAL_DISABLE_HC_FUSION + DS4_METAL_DISABLE_HC_NORM_FUSION) costs
    Delta_HC = 1 - ts_B / ts_A  <  0.08  (less than 8% of decode t/s),
    far below the 0.456 the forced-sync profile naively implies. This would confirm the
    45.6% is mostly a profiling artifact.

H1 is REFUTED if Delta_HC >= 0.30 (disabling HC-pre fusion costs >= 30% of t/s), which
    would mean HC-pre genuinely is about half of batch=1 decode and is already optimally
    fused (no cheap win either way).

## Method

Reuse the proven flag_ab.py harness pattern (interleaved legs x2 to cancel page-cache
drift, profiler OFF, steady-state gen>50 decode t/s, vm_stat pageins for ssd MB/s).
Same GGUF (DeepSeek-V4-Flash-IQ2XXS-w2Q2K ... imatrix), same prompt mix, cache 40GB,
-c 16384, --ssd-streaming. Script: expert_profile/sweep/hc_fusion_ab.py.

Configs (all use existing default-off env flags; no ds4 source change):
- A_baseline:          {} (all fusions on; default release path)
- B_no_hc_pre_fusion:  DS4_METAL_DISABLE_HC_FUSION=1, DS4_METAL_DISABLE_HC_NORM_FUSION=1
- C_no_all_fusions:    B + DISABLE_SHARED_DOWN_HC_FUSION, DISABLE_ATTN_OUT_HC_FUSION,
                       DISABLE_KV_FUSION, DISABLE_QKV_NORM_FUSION (total fusion ceiling)

Order: [A,B,C] x 2. Primary metric: ts_mean_all per config; Delta_HC = 1 - ts_B/ts_A;
Delta_ALL = 1 - ts_C/ts_A. Anchor sanity: ts_A should land ~15-16 t/s at 40GB warm
(prior results.json). Correctness of B/C reference paths is assumed (they are the
numerically-equivalent unfused fallbacks); this run measures t/s only.

## Decision rule (registered)

- Delta_HC < 0.03  -> HC-pre is NOT a meaningful steady-state cost. 45.6% confirmed
  artifact. No HC lever. Only remaining compute candidate is Q4_K attention matvec, which
  then REQUIRES a true (GPU-timestamp, sync-free) attribution to size before building.
- Delta_HC >= 0.30 -> HC-pre is genuinely ~half of decode and already optimally fused.
  No cheap win; only algorithmic HC change (antirez) or batching (blocked under streaming)
  could help. STOP.
- 0.03 <= Delta_HC < 0.30 -> ambiguous. Build the GPU-timestamp decode profiler (new flag,
  off by default) for a real per-stage attribution before any kernel work.
- Delta_ALL small (< ~0.05) -> the whole kernel-fusion class of lever is near its ceiling;
  do not pursue "fuse more kernels" as a strategy.

Expected outcome given H1 + the structural ceiling (~15 t/s, attention-bound, see
forgequant-ts-ceiling): Delta_HC small, Delta_ALL small -> the honest result is that there
is no cheap decode-t/s win on this box, and Q4_K attention (~+10%, accuracy-gated) is the
only remaining candidate and must be measured-not-assumed first.
