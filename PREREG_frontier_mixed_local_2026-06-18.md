# Prereg: mixed-local DS4 2-bit frontier

Date: 2026-06-18

## Purpose

Improve performance per model weight for local DS4 inference, without relying
on benchmark-derived calibration data.

Primary objective:

```text
better quality per GB, or better tokens/sec per GB, at the same evaluation gate
```

## Excluded Data

`coder.dat` and its benchmark-derived corpus are excluded from all new
optimization claims. Historical results from those files can be used only as
background diagnostics.

## Calibration Inputs

- `mixed_local_prompt.dat`: prompt-side local code/docs imatrix, benchmark
  disjoint. Used for 2-bit weight calibration.
- `mixed_local_live_reasoning.dat`: live thinking-mode capture from local
  prompts. Used only to freeze candidate Q4 layer sets.

## Candidate Arms

Baseline arms:

- `plain2bit`: existing DS4 IQ2XXS/w2Q2K template.
- `mixed-local-iq2`: same nominal 2-bit weight class, but calibrated with
  `mixed_local_prompt.dat`.

Boost candidates, to build only if the same-weight arm is not worse:

- `mixed-local-min2`: Q4_K on layers `[30, 37]`.
- `mixed-local-q4knee4`: Q4_K on layers `[30, 34, 36, 37]`.
- `mixed-local-stream6`: Q4_K on `[26, 30, 34, 36, 37, 39]`.
- `mixed-local-hot6`: Q4_K on `[30, 34, 36, 37, 39, 42]`.

## Gates

### Gate 1: same-weight calibration

Compare `plain2bit` vs `mixed-local-iq2`.

Pass if either:

- official-continuation avg NLL improves; or
- avg NLL is within noise while tokens/sec per GB improves; or
- speed is neutral and held-out task accuracy later improves.

Stop if `mixed-local-iq2` is clearly worse on avg NLL and speed is not better.

### Gate 2: Q4 budget allocation

Build at most one boost at a time due disk constraints. Preferred order:

1. `mixed-local-min2`
2. `mixed-local-q4knee4`
3. `mixed-local-stream6`
4. `mixed-local-hot6`

Move to the next arm only if the prior arm fails to provide a useful
quality-per-GB point.

### Gate 3: held-out task confirmation

No arm is confirmed by NLL alone. A release-worthy claim requires paired
held-out task evaluation with identical harness, context, cache, decode
settings, and McNemar analysis where applicable.

## Metrics

Required for every built arm:

- GGUF size in GB.
- official-continuation avg NLL.
- first-token match.
- greedy LCP.
- tokens/sec.
- tokens/sec per GB.
- notes on server errors, cap hits, or thermal/page-cache anomalies.

## Disk Policy

The current disk budget allows one additional large GGUF at a time. Do not
delete existing GGUFs without explicit user approval. If a boost must be built
after `mixed-local-iq2`, either request deletion of deprecated GGUFs or run a
build-score-delete cycle for each boost.

## Interpretation Rules

- NLL improvement without speed or held-out transfer is diagnostic only.
- Speed improvement with flat quality is a valid performance-per-weight win.
- Q4 boosts must be judged by delta quality per added GB, not raw quality.
- `stream6` beats `hot6` only if it is close in quality and better in speed or
  expected streamed bytes.

