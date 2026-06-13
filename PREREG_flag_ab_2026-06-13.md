# PRE-REGISTRATION: ds4 streaming I/O-flag A/B (decode t/s), 2026-06-13

Committed and sha256-recorded BEFORE measuring. t/s-only experiment (no accuracy, no rebuild).

## Why
Adversarial verification showed the SSD delivers ~7.5 GB/s (QD1, iostat-confirmed) to ~13
GB/s (multi-thread) for ds4's random 4MB pattern, while ds4 streams ~3.5 GB/s during decode
-> ~2.1x single-stream / ~3.7x concurrent bandwidth headroom. BUT decode is only weakly
bandwidth-bound (warm cache sweep: 24->48GB cut streamed bytes a lot, t/s rose only +26%),
so bandwidth headroom does NOT map 1:1 to t/s headroom.

Source read (ds4.c): the DECODE selected-expert path ALREADY overlaps expert load with
shared-expert compute by default (`metal_graph_use_iq2_selected_async_load` ON,
`overlap_selected_shared`). F_RDADVISE readahead + posix_madvise(WILLNEED) exist but are
OFF by default; the decode F_RDADVISE override (`metal_graph_decode_selected_readahead_override`)
is an ALTERNATIVE strategy gated by DS4_METAL_ENABLE_STREAMING_SELECTED_READAHEAD_SHARED_DELAY
and only fires when overlap is disabled.

## Hypothesis
Because the default decode path already overlaps I/O with compute, enabling the readahead/
madvise flags will give only a SMALL t/s change. Predicted |delta t/s| < 15% for every
config vs baseline; possibly null or slightly negative for the readahead-strategy config
(it removes the overlap). ssd_read (pageins MB/s) may rise under readahead (more aggressive
prefetch) even if t/s does not.

## Configs (same plain2bit GGUF, cache 40GB, decode-only, fixed length)
- A baseline: default env.
- B readahead+madvise (additive): DS4_METAL_ENABLE_STREAMING_READAHEAD=1,
  DS4_METAL_ENABLE_STREAMING_MADVISE_WILLNEED=1.
- C decode-readahead strategy (swap overlap->F_RDADVISE):
  DS4_METAL_DISABLE_STREAMING_SELECTED_SHARED_OVERLAP=1,
  DS4_METAL_ENABLE_STREAMING_SELECTED_READAHEAD_SHARED_DELAY=1,
  DS4_METAL_ENABLE_STREAMING_MADVISE_WILLNEED=1.

## Protocol
Profiler OFF. Interleaved order [A,B,C,A,B,C] (2 rounds) to cancel monotonic page-cache
warming drift (no sudo purge). Per leg: fresh server, warmup 4 MIX prompts, measure 4 MIX
prompts (same indices across legs), max_tokens=200, temp 0, think False. Metric: steady-state
(gen>50) decode t/s from the server log, plus ssd_read MB/s from vm_stat Pageins delta over
the measure window. Report per-leg and mean-by-config; round 2 (warm steady) is primary.

## Pass/readout
- PASS-for-headroom-reachable: some config beats baseline decode t/s by > 15% (real, flag-
  reachable t/s win). Otherwise: the default overlap path is already near the achievable
  t/s on this box, and the I/O margin is mostly NOT recoverable via these flags (it would
  need a deeper code change, or the bottleneck is compute, not I/O).
- Record whether ssd_read rises while t/s does not (= I/O sped up but not the binding term).

## Caveats
- No purge (no sudo); interleaving handles warm drift but absolute hit rates differ from a
  cold start. - 2 rounds is a small sample; report spread. - These flags may engage prefill
  paths more than decode; a null is informative, not proof no I/O win exists.
