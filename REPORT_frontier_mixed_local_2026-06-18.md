# Mixed-local DS4 2-bit frontier report

Date: 2026-06-18

## Objective

Improve local DS4 performance per model weight:

- better quality at the same GGUF size;
- or equal quality with better tokens/sec per GB;
- or a Q4 boost whose quality gain justifies its added GB and streaming cost.

## Status

Gate 1 completed. `mixed-local-iq2` does not pass as the next base for Q4
boost work.

A longer live-thinking capture completed after Gate 1. It confirmed the same
top-6 hot layer set as the short capture:

```text
[30, 37, 34, 36, 42, 39]
```

A proxy test with the already-built `coder-q4boost-v2` shows that Q4 hot-band
boosting can improve the lightweight quality score, but the current six-layer
mixed-precision shape is not a performance-per-weight win.

## Non-overfit Reset

The benchmark-derived `coder.dat` path is excluded from new claims. The active
calibration line is:

```text
mixed_local_prompt.dat      -> broad local prompt-side calibration
mixed_local_live_reasoning.dat -> live thinking/decode layer allocation signal
```

## Built/Planned Artifacts

- `mixed-local-iq2`: same-weight 2-bit local calibration.
- `mixed-local-min2`: Q4_K on `[30, 37]`.
- `mixed-local-q4knee4`: Q4_K on `[30, 34, 36, 37]`.
- `mixed-local-stream6`: Q4_K on `[26, 30, 34, 36, 37, 39]`.
- `mixed-local-hot6`: Q4_K on `[30, 34, 36, 37, 39, 42]`.

## Tooling Added

- `brain_live.py`: live read-only imatrix heatmap dashboard.
- `frontier_quality.py`: official-continuation NLL/first-token/LCP scorer.
- `frontier_speed.py`: DS4 local tokens/sec and tokens/sec-per-GB runner.

## Gate 1: Same-weight Calibration

Comparison:

```text
plain2bit vs mixed-local-iq2
```

Quality result:

| arm | size GB | avg NLL | delta vs plain | first-token | avg LCP | full LCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `plain2bit` | 86.720 | 0.373760 | 0.000000 | 62.0% | 5.87 | 9.0% |
| `mixed-local-iq2` | 86.720 | 0.393459 | +0.019700 | 67.0% | 5.99 | 10.0% |

Paired case wins by NLL:

```text
mixed-local-iq2 wins: 49
plain2bit wins:       51
ties:                 0
relative NLL change: +5.271%
```

Speed result, short local nothink run:

| arm | prompts | tokens | elapsed s | tok/s | tok/s/GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `plain2bit` | 4 | 384 | 76.241 | 5.037 | 0.05808 |
| `mixed-local-iq2` | 4 | 384 | 75.414 | 5.092 | 0.05872 |

Interpretation: speed is effectively neutral. The slight speed edge is too
small to offset the NLL regression.

Build result:

- Output: `/Users/chinaski/Beep/ds4-models/DeepSeek-V4-Flash-mixed-local-iq2.gguf`
- Manifest: `/Users/chinaski/Beep/ds4-models/DeepSeek-V4-Flash-mixed-local-iq2.gguf.manifest.json`
- Bytes: `86720111648`
- Build duration: `5125s`
- Imatrix: `/Users/chinaski/Beep/ds4-models/mixed_local_prompt.dat`
- Output SHA-256 prefix: `9ec465cc43f8b18e`
- DS4 git: `c1cdf20`

Gate decision: stop this branch as a base for boost work. Do not build
`mixed-local-min2` from `mixed-local-iq2` unless explicitly running an
exploratory/negative-control branch.

## Gate 2: Q4 Budget Allocation

Build order, if Gate 1 survives:

1. `mixed-local-min2`
2. `mixed-local-q4knee4`
3. `mixed-local-stream6`
4. `mixed-local-hot6`

Status: blocked by Gate 1. The boost recipes remain useful hypotheses, but the
same-weight base did not improve enough to justify spending more disk/GPU on
boost builds from it.

## Gate 2 Proxy: Existing q4boost-v2

This is not a clean confirmatory run. `coder-q4boost-v2` comes from the old
benchmark-calibrated line, so it is used here only as a mechanical proxy for
"what happens if we spend Q4 on mostly the same hot band".

Layer overlap with the long live-thinking hot-6:

```text
live hot-6:       [30, 34, 36, 37, 39, 42]
q4boost-v2 proxy: [30, 31, 34, 37, 39, 42]
overlap:          5 / 6
```

Quality proxy, `plain2bit` vs `coder-q4boost-v2-proxy`:

| arm | size GB | avg NLL | delta vs plain | first-token | avg LCP | full LCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `plain2bit` | 86.72 | 0.373760 | 0.000000 | 62.0% | 5.87 | 9.0% |
| `coder-q4boost-v2-proxy` | 97.59 | 0.346905 | -0.026855 | 67.0% | 7.45 | 17.0% |

Paired case wins by NLL:

```text
coder-q4boost-v2-proxy wins: 61
plain2bit wins:              39
ties:                        0
relative NLL change:        -7.185%
```

Speed proxy, short local nothink run, cache capped to 28GB:

| arm | prompts | tokens | tok/s | tok/s/GB |
| --- | ---: | ---: | ---: | ---: |
| `plain2bit` | 4 | 384 | 4.830 | 0.05569 |
| `coder-q4boost-v2-proxy` | 4 | 384 | 4.077 | 0.04178 |

Derived tradeoff:

```text
quality NLL improvement:     +7.185%
size increase:              +12.535%
tok/s change:               -15.590%
tok/s/GB change:            -24.992%
inverse-NLL-per-GB change:   -4.259%
NLL x GB change:             +4.449%
```

Interpretation: the proxy improves raw quality but loses the stated objective
of performance per model weight. This points toward smaller boosts, especially
the four-layer knee `[30,34,36,37]`, or toward a dynamic/cache-aware method
rather than a static six-layer Q4 upcast.

## Dry-run: Four-layer Knee Size

A non-writing `deepseek4-quantize --dry-run` for a four-layer knee
`[30,34,36,37]` estimates:

```text
type_changes: 12
approx_file_bytes: 93,967,868,896
approx_size: 93.97 GB
```

This is much closer to the performance-per-weight objective than the six-layer
proxy, but still cannot be built with the current free space.

## Gate 3: Clean Four-layer Knee

After freeing old reproducible GGUFs, a temporary donor was built from
`mixed_local_live_reasoning_long.dat`, then layers `[30,34,36,37]` were spliced
into the original plain 2-bit baseline. The final arm is:

```text
/Users/chinaski/Beep/ds4-models/DeepSeek-V4-Flash-plain-live-knee4-splice.gguf
```

The temporary donor GGUF was removed after splice; its manifest was kept.

Splice payload delta vs plain:

```text
+7,247,757,312 bytes
+6.75 GiB payload
```

Quality proxy, `plain2bit` vs `plain-live-knee4`:

| arm | size GB | avg NLL | delta vs plain | first-token | avg LCP | full LCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `plain2bit` | 86.72 | 0.373760 | 0.000000 | 62.0% | 5.87 | 9.0% |
| `plain-live-knee4` | 93.97 | 0.353841 | -0.019919 | 71.0% | 7.19 | 11.0% |

Paired case wins by NLL:

```text
plain-live-knee4 wins: 64
plain2bit wins:        36
ties:                   0
relative NLL change:   -5.329%
```

Speed proxy, short local nothink run, cache 31GB:

| arm | prompts | tokens | tok/s | tok/s/GB |
| --- | ---: | ---: | ---: | ---: |
| `plain2bit` | 4 | 384 | 4.593 | 0.05296 |
| `plain-live-knee4` | 4 | 384 | 4.154 | 0.04421 |

Derived tradeoff:

```text
quality NLL improvement:     +5.329%
size increase:               +8.358%
tok/s change:                -9.556%
tok/s/GB change:            -16.532%
inverse-NLL-per-GB change:   -2.518%
NLL x GB change:             +2.583%
```

Interpretation: knee4 is a valid quality arm and is much cleaner than the proxy,
but it is still not a performance-per-weight win. The next smaller frontier arm
is `[30,34,37]`, using the knee4 GGUF as a donor and splicing only three Q4
layers into the plain baseline.

## Gate 4: Clean Smaller Frontier Sweep

After the four-layer knee improved quality but failed the performance-per-weight
target, we spliced progressively smaller clean candidates into the original
plain 2-bit baseline. All non-selected tensors stay byte-identical to the
baseline.

Summary:

| arm | size GB | dNLL % | first % | LCP | tok/s | tok/s/GB d% | inv-NLL/GB d% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| knee4 `[30,34,36,37]` | 93.968 | -5.329 | 71.0 | 7.19 | 4.154 | -16.530 | -2.518 |
| knee3 `[30,34,37]` | 92.156 | -4.862 | 72.0 | 7.22 | 4.233 | -9.276 | -1.089 |
| knee2 `[30,34]` | 90.344 | -4.180 | 70.0 | 6.81 | 4.562 | -6.166 | +0.176 |
| down2 `[30,34] w2` | 87.727 | -1.171 | 63.0 | 6.07 | 4.549 | -5.047 | +0.024 |
| gateup2 `[30,34] w1+w3` | 89.337 | -2.342 | 71.0 | 6.65 | 4.504 | -5.846 | -0.602 |
| knee1 `[30]` | 88.532 | -1.708 | 68.0 | 6.49 | 4.683 | -6.102 | -0.345 |
| knee1 `[34]` | 88.532 | -2.056 | 67.0 | 6.43 | 4.725 | -4.734 | +0.009 |
| knee2 `[30,37]` quality-only | 90.344 | -2.582 | 71.0 | 7.43 | skipped | skipped | -1.467 |

Current best retained GGUF:

```text
/Users/chinaski/Beep/ds4-models/DeepSeek-V4-Flash-plain-live-knee2-3034-splice.gguf
```

Interpretation:

- `knee2 [30,34]` is the best current candidate for quality per model weight.
  It is only a small win on `inverse-NLL/GB` (+0.176%), but it is the first clean
  arm that beats the baseline on that metric.
- It is not a speed-per-GB win. The speed run loses about 2.25% raw tok/s and
  about 6.17% tok/s/GB.
- Smaller family-selective variants are informative but not better:
  `down2` is almost neutral quality-per-GB but too weak; `gateup2` improves
  first-token match but loses quality-per-GB.
- DS4 runtime constraint discovered during testing: gate and up expert tensors
  must share the same quant type within a layer. `gate+down` with `up` left at
  IQ2 is rejected. Valid family tests are `down` alone, `gate+up`, or full
  `gate+up+down`.
- `[30,37]` has the strongest LCP in this sweep, but NLL is much weaker than
  `[30,34]` at the same size, so it is not the primary performance-per-weight
  candidate.

Disk cleanup:

- Kept the best clean candidate GGUF (`knee2 [30,34]`) plus manifests/results.
- Removed non-winning GGUF payloads after measurement.
- Current free space after cleanup: about 223 GiB.
- The `plain-live-knee2-3034-splice` recipe currently references the deleted
  `knee3` donor. The final GGUF and manifest are present; reproducing it from
  scratch requires rebuilding the donor or temporarily keeping it again.

## Research Readout

The papers point away from more layer-wide brute force and toward MoE-specific
allocation:

- DeepSeek-V3 confirms the relevant architecture class: large sparse MoE with
  MLA and DeepSeekMoE, 671B total parameters and 37B activated per token.
  Source: https://arxiv.org/abs/2412.19437
- QuantMoE-Bench argues that fixed precision across an MoE is suboptimal and
  that MoE sparse routing creates different quantization requirements across
  structures and linear layers. Source: https://arxiv.org/abs/2406.08155
- MoEQuant identifies inter-expert and intra-expert calibration imbalance and
  proposes expert-balanced sampling plus affinity-guided quantization. Source:
  https://arxiv.org/abs/2505.03804
- EAQuant targets exactly the failure modes we should measure next: activation
  outliers, routing instability, and sparse expert calibration. Source:
  https://arxiv.org/abs/2506.13329
- VSRAQ, a June 2026 paper, focuses on preserving router values, expert order,
  and top-k margins after quantization. This maps directly to a DS4 route-trace
  diagnostic. Source: https://arxiv.org/abs/2606.05688
- BitsMoE, also June 2026, proposes spectral-energy-guided bit allocation for
  MoE experts, using SVD components as finer allocation units than whole layers.
  Source: https://arxiv.org/abs/2606.00079
- Mixture Compressor combines expert-level mixed precision with dynamic expert
  pruning/token pruning. Source: https://arxiv.org/abs/2410.06270
- PreMoE is especially relevant to our pruning direction: on DeepSeek-R1 it
  reports that naive frequency rankings can fail badly, while top-k/thresholded
  utility rankings preserve much more capability. It also shows that
  domain-specialized pruning can degrade out-of-domain behavior, matching our
  decision to avoid benchmark-derived `coder.dat` claims. Source:
  https://arxiv.org/abs/2505.17639
- REAP argues that one-shot expert pruning can beat expert merging on
  generative tasks when saliency combines router gate-values with expert
  activation norms. Our current DS4 profile gives gate mass and count; activation
  norm would require a deeper runtime trace. Source:
  https://arxiv.org/abs/2510.13999
- KIVI and KVQuant are relevant for long-context throughput and memory pressure,
  but they are secondary for the current short-prompt weight-sweep because DS4
  already uses MLA and our bottleneck here is routed expert streaming. Sources:
  https://arxiv.org/abs/2402.02750 and https://arxiv.org/abs/2401.18079
- QuIP and AQLM are useful extreme-2bit dense-model references, but not drop-in
  DS4 fixes. They suggest future work around incoherence/additive quantization
  formats rather than Q4 splicing. Sources: https://arxiv.org/abs/2307.13304
  and https://arxiv.org/abs/2401.06118
- HOBBIT, DynaExq, EdgeMoE/Fate, and DuoServe-MoE are the most relevant speed
  papers. The common theme is not "more Q4 everywhere", but dynamic expert
  residency, prefetch, precision demotion/promotion, and phase-aware scheduling.
  The DS4-specific version should optimize SSD bytes per decoded token, not
  generic HBM residency. Sources: https://arxiv.org/abs/2411.01433,
  https://arxiv.org/abs/2511.15015, https://arxiv.org/abs/2508.18983,
  https://arxiv.org/abs/2502.12224, https://arxiv.org/abs/2509.07379
- DeepSeek's MTP layer remains a plausible future speed-up path through
  self-speculative decoding, but it is a runtime feature, not a quantization
  recipe. Source: https://arxiv.org/abs/2412.19437 and
  https://arxiv.org/abs/2509.18362

## Overnight Expert-profile Plan

The next experiment is deliberately rebuild-free:

1. Run a full `DS4_EXPERT_PROFILE_FULL=1` route profile on the broad local prompt
   mix, not benchmark answers.
2. Generate multiple CPU-router prune masks from that profile:
   - fixed local `top128`;
   - adaptive global `top128-equivalent` with a per-layer floor;
   - adaptive coverage masks such as `95%`, `97%`, `99%` router gate mass.
3. Score each mask with the official-continuation scorer, using the same plain
   2-bit GGUF and `DS4_METAL_ENABLE_STREAMING_IQ2_CPU_ROUTER=1`.
4. Only if quality is close to baseline, run speed smoke tests. The expected
   win is not smaller GGUF-on-disk yet; it is less expert-cache thrash and fewer
   SSD reads per decoded token.

## Overnight Expert-profile Result

Profile artifact:

```text
/Users/chinaski/Beep/ds4-models/_frontier/expert_profile_local_full_20260618T231824/profile.json
```

Drive corpus: 240 local DS4/forgequant codebase prompts, not benchmark-answer
data. Each row has a system+user chat prompt. Full run: 2,972,160 routed expert
selections.

LRU weighted hit curve:

| K experts/layer | weighted hit |
| ---: | ---: |
| 16 | 52.94% |
| 32 | 65.03% |
| 64 | 77.93% |
| 128 | 91.38% |
| 256 | 99.70% |

Top-K experts needed to cover router gate mass, median across layers:

| coverage | median K | p90 K | max K |
| ---: | ---: | ---: | ---: |
| 80% | 63 | 75 | 171 |
| 90% | 94 | 109 | 208 |
| 95% | 125 | 139 | 229 |
| 99% | 181 | 195 | 249 |

Interpretation: the profile confirms broad routing. It is not uniform noise:
some middle layers are materially more concentrated, but a static expert subset
has to keep a surprisingly large fraction of experts to preserve the local mix.

### Static Pruning Test

Masks generated from the full profile:

| mask | pruned experts | kept/layer shape |
| --- | ---: | --- |
| `top128_weight` | 5120 | fixed 128 on routed layers |
| `cov99` | 3122 | median 179, min 159, max 196 |
| `cov97` | 4569 | median 144, min 119, max 164 |
| `cov95` | 5359 | median 122, min 100, max 144 |
| `global128_weight_min64` | 5120 | median 128, min 105, max 151 |

Quality, official-continuation scorer:

| arm | avg NLL | dNLL vs plain | first-token | avg LCP |
| --- | ---: | ---: | ---: | ---: |
| `plain2bit` | 0.373760 | 0.00% | 62.0% | 5.87 |
| `top128_weight` | 0.657879 | +76.02% | 60.0% | 5.09 |
| `cov99` | 0.494765 | +32.38% | 61.0% | 5.55 |

Speed diagnostic, CPU-router apples-to-apples, 4 local prompts:

| arm | tok/s | tok/s/GB |
| --- | ---: | ---: |
| `plain2bit-cpurouter` | 5.0725 | 0.058493 |
| `cov99` | 5.1152 | 0.058985 |

Decision: static expert pruning is not a useful frontier for the current broad
local mix. Even the conservative `cov99` mask loses too much quality and buys
only about +0.8% short-run speed, likely within noise. The next useful path is
not "prune experts harder"; it is either route-preserving quantization or
runtime dynamic residency/prefetch.

### Knee2 Routing Consistency

Profile artifact:

```text
/Users/chinaski/Beep/ds4-models/_frontier/expert_profile_knee2_3034_20260619T004053/profile.json
```

Run: same 240 local prompts, same max_tokens=48. Runtime: 4235s, 17.6s/prompt.

Compared to the plain 2-bit full profile:

```text
median weighted JS divergence: 0.002297
median top16 overlap:          93.8%
median top32 overlap:          93.8%
```

Most-changed layers by JS divergence are still small movements. The two Q4
boost layers are not causing broad route collapse:

```text
layer 30: jsd=0.002894, top16 overlap=100.0%, top32 overlap=96.9%, k95 132->135
layer 34: jsd=0.002663, top16 overlap=87.5%,  top32 overlap=93.8%, k95 114->116
```

Interpretation: `knee2 [30,34]` is route-stable. Its quality gain is unlikely to
come from a chaotic router distribution shift; it looks like the same routing
pattern with better expert math in two layers.

Debug artifacts:

```text
/Users/chinaski/Beep/ds4-models/_frontier/expert_profile_knee2_3034_20260619T004053/route_diff_vs_plain.tsv
/Users/chinaski/Beep/ds4-models/_frontier/expert_profile_knee2_3034_20260619T004053/route_diff_vs_plain.svg
```

Speed smoke, cache 40GB, same 4 local prompts:

| arm | tok/s | tok/s/GB |
| --- | ---: | ---: |
| `plain2bit-cache40` | 5.252 | 0.06056 |
| `knee2-3034-cache40` | 4.917 | 0.05442 |

Delta:

```text
raw tok/s:   -6.39%
tok/s/GB:   -10.14%
```

Decision: `knee2 [30,34]` remains the best clean quality-per-weight candidate
from the Q4 splice sweep, but it is not a speed arm. The research path should
separate "quality boost" from "speed boost": keep `knee2` as a quality baseline,
then seek speed through runtime/cache policy rather than more static Q4 layers.

### Cache-size Speed Sweep

Short speed sweep, same 4 local prompts, `max_tokens=96`:

| arm | cache request | effective cache | tok/s | tok/s/GB |
| --- | ---: | ---: | ---: | ---: |
| `plain2bit` | 24GB | 3640 experts | 4.916 | 0.05669 |
| `knee2 [30,34]` | 24GB | 3640 experts | 4.719 | 0.05224 |
| `plain2bit` | 32GB | 4854 experts | 3.913 | 0.04512 |
| `knee2 [30,34]` | 32GB | 4854 experts | 4.366 | 0.04833 |
| `plain2bit` | 40GB | capped to 36GB / 5461 experts | 5.101 | 0.05882 |
| `knee2 [30,34]` | 40GB | capped to 36GB / 5461 experts | 4.790 | 0.05302 |

Interpretation:

- 40GB requested cache, capped internally to 36GB, is best for plain and best
  for knee2 in this short sweep.
- 32GB is anomalously slow, especially for plain; repeat before treating it as
  a stable curve. It may be cache/OS pressure noise or a bad interaction with
  this tiny prompt sample.
- Cache tuning does not rescue `knee2` as a speed arm. At the best measured
  cache point here, it still loses raw speed and tok/s/GB versus plain.

Cache sweep artifact:

```text
/Users/chinaski/Beep/ds4-models/_frontier/cache_sweep_20260619T015600/cache_sweep_summary.json
```

## Follow-up: Hotlist Residency Seed

The next runtime lever tested was expert-cache hotlist seeding. The existing
runtime hotlist hook was initially misleading: with the normal speed runner, the
hotlist seed ran after prompt prefill had already filled the expert cache, so
the log reported:

```text
ds4: Metal streaming expert hotlist seed skipped preload=4096 current=5461
```

To test the idea honestly, a guarded experimental hook was added in `ds4.c`:

```text
DS4_METAL_STREAMING_EXPERT_HOTLIST_BEFORE_PREFILL=1
```

This seeds the streaming expert cache before layer-major prefill when the
normal hotlist feature is enabled. Build check:

```text
make -j8 ds4-server
```

Speed smoke, plain 2-bit, cache request 40GB, same 4 local prompts:

| policy | tok/s | tok/s/GB | notes |
| --- | ---: | ---: | --- |
| no effective hotlist seed | 4.806 | 0.05542 | hotlist disabled |
| built-in hotlist after pre-prefill hook | 4.890 | 0.05639 | loaded 4096 experts |
| profile global hotlist after pre-prefill hook | 4.274 | 0.04928 | loaded 4096 experts |
| profile balanced routed/count hotlist | 4.244 | 0.04894 | 40 routed layers, 102-103 experts/layer |
| profile balanced routed/weight hotlist | 4.215 | 0.04860 | 40 routed layers, 102-103 experts/layer |

Artifacts:

```text
/Users/chinaski/Beep/ds4-models/_frontier/hotlist_prefill_ab_20260619T091403/hotlist_prefill_ab_summary.json
/Users/chinaski/Beep/ds4-models/_frontier/hotlist_balanced_ab_20260619T091836/hotlist_balanced_ab_summary.json
/Users/chinaski/Beep/ds4-models/_frontier/expert_profile_local_full_20260618T231824/hotlist_balanced_routed_count_4096.txt
/Users/chinaski/Beep/ds4-models/_frontier/expert_profile_local_full_20260618T231824/hotlist_balanced_routed_weight_4096.txt
```

Decision: static prefill hotlists are not the speed breakthrough. Even a
profile-derived routed-only balanced hotlist is worse than the built-in one.
This strongly suggests that the cache seed must be prompt-adaptive: use the
experts actually selected during prefill, or a short rolling router trace, rather
than a global popularity table.

## Follow-up: Adaptive Prefill Expert-Cache Seed

The prompt-adaptive variant was then tested with the existing DS4 experimental
prefill seed feature. This uses the experts selected by the router on the last
`K` prefill tokens and seeds those experts into the streaming cache before
decode. Static hotlists were disabled for isolation:

```text
DS4_METAL_DISABLE_STREAMING_EXPERT_HOTLIST=1
DS4_METAL_ENABLE_STREAMING_PREFILL_CACHE_SEED=1
DS4_METAL_STREAMING_PREFILL_CACHE_SEED_K=<K>
DS4_METAL_STREAMING_PREFILL_CACHE_SEED_PROFILE=1
```

Speed smoke, plain 2-bit, cache request 40GB, same 4 local prompts,
`max_tokens=96`:

| policy | tok/s | tok/s/GB | delta vs no-seed | seed work |
| --- | ---: | ---: | ---: | --- |
| no hotlist, no prefill seed | 4.121 | 0.04752 | baseline | none |
| prefill seed `K=1` | 4.364 | 0.05033 | +5.90% | 43 rows, 8-20 ms |
| prefill seed `K=4` | 4.353 | 0.05019 | +5.61% | 172 rows, 35-67 ms |
| prefill seed `K=16` | 4.315 | 0.04976 | +4.70% | 688 rows, 174-223 ms |
| prefill seed `K=64` | 4.183 | 0.04823 | +1.49% | 2752 rows, 612-748 ms |

Log verification confirmed the seed path ran for each prompt, for example:

```text
ds4: Metal streaming prefill expert-cache seed k=1 layers=43 rows=43 time=8.458 ms
ds4: Metal streaming prefill expert-cache seed k=4 layers=43 rows=172 time=34.860 ms
ds4: Metal streaming prefill expert-cache seed k=64 layers=43 rows=2752 time=650.742 ms
```

Artifacts:

```text
/Users/chinaski/Beep/ds4-models/_frontier/prefill_seed_sweep_20260619T092449/speed_seed_baseline.summary.json
/Users/chinaski/Beep/ds4-models/_frontier/prefill_seed_sweep_20260619T092449/speed_seed_k1.summary.json
/Users/chinaski/Beep/ds4-models/_frontier/prefill_seed_sweep_20260619T092449/speed_seed_k4.summary.json
/Users/chinaski/Beep/ds4-models/_frontier/prefill_seed_sweep_20260619T092449/speed_seed_k16.summary.json
/Users/chinaski/Beep/ds4-models/_frontier/prefill_seed_sweep_20260619T092449/speed_seed_k64.summary.json
```

Decision: this is the first clean speed-positive runtime result in this branch.
It is not an accuracy improvement and it is still a short smoke, but it is
important because it is prompt-adaptive and does not rely on benchmark-derived
imatrix data. The curve also looks sensible: tiny windows help, very large
windows add overhead and cache pollution. Repeat `K=1` and `K=4` on a wider,
mixed prompt set before promoting this to a default.

Replication on 8 prompts changed the verdict. The short positive result did not
generalize when the seed was isolated from the hotlist:

| policy | tok/s | tok/s/GB | delta vs no-hotlist baseline |
| --- | ---: | ---: | ---: |
| no hotlist, no prefill seed | 4.413 | 0.05089 | baseline |
| no hotlist, prefill seed `K=1` | 3.548 | 0.04091 | -19.61% |
| no hotlist, prefill seed `K=4` | 3.920 | 0.04520 | -11.18% |
| built-in hotlist pre-prefill | 4.259 | 0.04911 | -3.50% |
| built-in hotlist + prefill seed `K=1` | 4.282 | 0.04938 | -2.97% |
| built-in hotlist + prefill seed `K=4` | 4.398 | 0.05072 | -0.35% |

Prompt-level behavior explains the reversal. `K=1` was fragile: it helped some
early prompts, then lost badly when decode moved away from the final prefill
token's route. `K=4` over the built-in hotlist was the least fragile arm and
nearly matched the no-hotlist baseline while improving over built-in-only by
+3.27%, but it is still not a net win in this run.

Replication artifacts:

```text
/Users/chinaski/Beep/ds4-models/_frontier/prefill_seed_stack_20260619T093439/nohotlist_noseed.summary.json
/Users/chinaski/Beep/ds4-models/_frontier/prefill_seed_stack_20260619T093439/nohotlist_k1.summary.json
/Users/chinaski/Beep/ds4-models/_frontier/prefill_seed_stack_20260619T093439/nohotlist_k4.summary.json
/Users/chinaski/Beep/ds4-models/_frontier/prefill_seed_stack_20260619T093439/builtin_noseed.summary.json
/Users/chinaski/Beep/ds4-models/_frontier/prefill_seed_stack_20260619T093439/builtin_k1.summary.json
/Users/chinaski/Beep/ds4-models/_frontier/prefill_seed_stack_20260619T093439/builtin_k4.summary.json
```

Updated decision: do not enable the current prefill seed by default. Keep
`built-in hotlist + K=4` as a research hint, not a product/default setting. The
result points toward a rolling decode-time policy: the seed must follow the
route as generation evolves, not only snapshot the final prefill tokens.

### Cache Diagnostic

To avoid guessing from tok/s alone, `ds4-server` was locally patched to print
the existing Metal memory/cache report at shutdown when
`DS4_METAL_MEMORY_REPORT=1` is set. This exposes the already-present streaming
expert cache counters in the server path:

```text
DS4_METAL_MEMORY_REPORT=1
DS4_METAL_STREAMING_EXPERT_TIMING_SUMMARY=1
DS4_METAL_STREAMING_EXPERT_LAYER_STATS=1
DS4_METAL_STREAMING_EXPERT_LAYER_STATS_DELTA=1
```

Mini diagnostic, 2 prompts, `max_tokens=48`, logging-heavy and therefore not a
speed benchmark:

| policy | hits | misses | hit rate | evictions | miss pread | pread ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| no hotlist, no prefill seed | 273799 | 19031 | 0.935 | 13570 | 125.45 GiB | 8033.1 |
| built-in hotlist + prefill seed `K=4` | 280970 | 18020 | 0.940 | 12559 | 118.78 GiB | 6927.2 |

Mechanistic read: `built-in + K=4` did improve cache behavior in this diagnostic
run: about -5.3% misses, -7.5% evictions, -5.3% pread bytes, and -13.8% pread
time. That validates the direction even though the 8-prompt speed replication
was not a net win. The likely issue is that a one-shot prefill seed reduces
early misses but cannot follow route drift during decode; some prompts still
move to different experts after generation begins.

Worst miss layers stayed concentrated in later routed layers. Top examples:

```text
no-hotlist:      layer 35 misses=575, layer 39 misses=557, layer 41 misses=525
built-in + K=4: layer 39 misses=516, layer 40 misses=503, layer 32 misses=498
```

Diagnostic artifacts:

```text
/Users/chinaski/Beep/ds4-models/_frontier/cache_diag_20260619T095852/diag_nohotlist.summary.json
/Users/chinaski/Beep/ds4-models/_frontier/cache_diag_20260619T095852/diag_builtin_k4.summary.json
```

### Literature Cross-Check

Recent MoE inference and quantization work lines up with the empirical result:
static popularity is weaker than prompt/route-adaptive cache policy.

- DeepSeek-V4-Flash is a 284B total / 13B activated MoE with 1M context, and the
  official mixed-precision release uses FP4 for MoE experts and FP8 for most
  other parameters. NVIDIA's model coverage describes the local architecture as
  a 43-layer all-MoE backbone with 256 routed experts plus one shared expert,
  top-6 routing, hash-clustering gates in early blocks, and hybrid attention.
  Sources: [DeepSeek HF model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash),
  [NVIDIA NeMo AutoModel notes](https://docs.nvidia.com/nemo/automodel/nightly/model-coverage/llm/deepseek-ai/dsv4-flash.html).
- MoE-Infinity argues for sequence-level expert activation tracing and
  sparsity-aware expert cache replacement/prefetch on personal machines. This
  directly supports the next DS4 experiment: a rolling route trace during decode,
  not only a prefill-end seed.
  Source: [arXiv:2401.14361](https://arxiv.org/abs/2401.14361).
- Fate reports cross-layer gate-input prefetching and shallow-favoring expert
  caching, plus popularity-aware hybrid quantization for cache and I/O. For DS4,
  this suggests testing adjacent-layer router/gate signals as a low-cost
  predictor before expert execution.
  Source: [arXiv:2502.12224](https://arxiv.org/html/2502.12224v2).
- Pre-gated MoE frames the core problem as the sequential dependency between
  expert selection and expert execution. Full pre-gating requires model changes
  or training, but a runtime approximation could use already-computed gate inputs
  or recent route traces to decouple I/O from execution.
  Source: [Microsoft Research ISCA 2024 PDF](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/05/isca24_pregated_moe_camera_ready.pdf).
- MoEQuant identifies inter-expert and intra-expert imbalance as key reasons
  generic PTQ degrades MoE models. This is the clean replacement for the old
  benchmark-derived `coder.dat`: build calibration from model/router coverage,
  not benchmark answers.
  Source: [arXiv:2505.03804](https://arxiv.org/abs/2505.03804).
- A MoE PTQ benchmark finds that MoE structures need different bit allocations
  across blocks, experts, and linear weights. This supports moving beyond
  layer-wide Q4 splices toward expert- or tensor-family-aware bit allocation.
  Source: [arXiv:2406.08155](https://arxiv.org/html/2406.08155v1).
- QMoE shows that sub-1-bit MoE compression can work, but only with a custom
  compressed format and bespoke GPU decoding kernels. That is useful as a
  frontier direction, but it is not a quick GGUF recipe tweak.
  Source: [arXiv:2310.16795](https://arxiv.org/abs/2310.16795).

## Next Research Moves

1. Prototype rolling router-trace prefetch.
   The prefill-only seed is too brittle. The real frontier is a short rolling
   trace during decode: use the last 1-4 generated tokens to prefetch or raise
   priority for likely next-token experts. This should keep the prompt-adaptive
   property without the static-hotlist failure mode.

2. Add cache-hit/fault instrumentation.
   Current speed numbers tell us the outcome, not the mechanism. Add counters
   for expert-cache hits, misses, evictions, and seed-caused evictions per layer
   so prompt-level slowdowns can be linked to concrete cache behavior.

3. Build a routing-consistency harness.
   Add or expose a DS4 trace that records selected expert IDs per token/layer,
   then compare baseline vs candidate with top-k overlap, ordering agreement,
   and boundary-margin flips. This is the most direct follow-up from EAQuant and
   VSRAQ.

4. Use expert profile, not just layer heat.
   DS4 already has `DS4_EXPERT_PROFILE_FULL`; use it on the live local prompt
   mix to compute per-expert frequency/weight curves. The current layer-wide Q4
   boost is too coarse.

5. Test expert-balanced calibration.
   Create an imatrix capture set that deliberately increases coverage of rare
   experts without using benchmark answers. This follows MoEQuant and should
   reduce the overfit risk that killed the old `coder.dat` line.

6. Make the objective cache-aware.
   Layer 37 improved LCP but appears worse for cache and NLL. Future layer
   ranking should score `quality gain - byte cost - cache miss cost`, not just
   activation energy.

7. Investigate per-expert or per-block Q4.
   Current GGUF tensors are layer/family tensors; true expert-level mixed
   precision will likely require tensor splitting or runtime/kernel changes.
   This is the real frontier if we want a material win over `knee2`.

8. Keep `knee2 [30,34]` as the current deployable experimental arm.
   It is not a speed arm, but it is the cleanest current quality-per-weight
   improvement and a solid baseline for the next route-aware experiments.
