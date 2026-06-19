# DS4 / ForgeQuant 2-bit frontier plan

Date: 2026-06-18

## 2026-06-18 pivot: benchmark imatrix removed

`coder.dat` is deprecated for new research. It was generated from coding
benchmark-style data and the held-out campaign showed that its gains were
benchmark-local. It has been moved to quarantine and `forge_streaming_alloc.py`
now refuses it by default.

The next valid prompt-side calibration source is `mixed_local_prompt.dat`, built
from benchmark-disjoint local code/docs. It maps prefill plus think/nothink
formatting, not generated reasoning trajectories. A thinking-specific claim
still requires live-neutral decode capture. No new frontier claim can be made
from `coder.dat`.

Live-neutral decode capture has now started with
`mixed_local_live_reasoning.dat`. It maps actual thinking-mode generation from
local non-benchmark prompts. Treat it as the preferred source for reasoning
allocation hypotheses; see `REPORT_live_reasoning_capture_2026-06-18.md`.

This is the working plan for the next ForgeQuant research loop. The goal is not
to find another pretty seen-set win. The goal is to improve local DS4 inference
under low-RAM constraints, where the true objective is:

```
capability retained per byte streamed per generated token
```

The current evidence says that static Q4 layer boosting can improve local
distribution fidelity, but it did not transfer to the held-out task suite. The
next work must therefore combine quality, route stability, streaming cost, and
reproducibility in one gate.

## 0. Fixed facts from the current test campaign

### 0.1 ForgeQuant surface

- ForgeQuant is an orchestrator, not a new quantizer.
- It drives DS4 quantization, imatrix collection, recipe resolution, and GGUF
  splice/reuse.
- Current practical output types are `iq2_xxs`, `q2_k`, `q4_k`, and `q8_0`.
- A GGUF tensor has one quant type, so true per-expert mixed precision is not
  naturally expressible today.
- Current practical levers:
  - family-level asymmetric types (`w1/w3=iq2_xxs`, `w2=q2_k`);
  - imatrix calibration;
  - whole-layer routed expert boost to `q4_k`;
  - expert prune mask through DS4 CPU-router path;
  - runtime cache and SSD-streaming configuration.

### 0.2 Outcomes

- Seen-set `coder-q4boost-v2` was positive:
  - coding pool: 20 wins / 8 losses;
  - exact McNemar p=0.036;
  - no obvious knowledge tax in that run.
- Held-out BigCodeBench killed the confirmation:
  - base-only 16, model-only 16;
  - delta 0.0;
  - p=1.000.
- Official-continuation NLL still shows real local fidelity gains:
  - `q2`: about 0.388 avg NLL;
  - `hot6`: about 0.354;
  - `sens6`: about 0.356;
  - `last6`: about 0.356;
  - `hot12`: about 0.337.
- Size/cost:
  - `coder-iq2`: about 86.7 GB;
  - six-layer Q4 boost: about 97.6 GB;
  - one full routed expert layer boosted to Q4 costs about 1.8 GB.

### 0.3 Interpretation

The Q4 boost is not fake. It improves next-token distribution fidelity on the
official-continuation probe. The problem is that the quality signal is not yet a
task-generalizing signal. The research loop should treat NLL as a diagnostic,
not as a release gate by itself.

## 1. Research thesis

Low-RAM DS4 optimization is no longer mainly a question of "which six layers are
hot." It is a three-way allocation problem:

1. Which weights matter for capability?
2. Which weights are actually read at decode time?
3. Which weights can be made more accurate without increasing the slow path?

For local MoE inference, a precision upgrade is valuable only if its quality
benefit survives:

- held-out task evaluation;
- route agreement checks;
- measured tokens/sec;
- streaming miss cost.

The first frontier is therefore streaming-aware precision allocation. The second
frontier is better 2-bit math.

## 2. Hard rules for the next campaign

### 2.1 No more unregistered success claims

A recipe can be called "promising" after local metrics. It can be called
"confirmed" only after a registered held-out run.

Required for confirmation:

- predeclared model pair;
- predeclared dataset split;
- identical harness;
- identical context and decode settings;
- exact McNemar test for paired pass/fail tasks;
- raw per-case artifacts kept;
- speed and size recorded.

### 2.2 Quality gates

Each candidate recipe must report all of:

- official-continuation avg NLL;
- first-token match;
- greedy LCP;
- held-out task pass/fail;
- domain-negative control if relevant;
- route agreement if the recipe touches routing-sensitive weights;
- model size;
- approximate expected streamed bytes per generated token;
- measured tokens/sec on the same DS4 binary.

### 2.3 Stop conditions

Stop a branch if any of these happen:

- seen-set win disappears on held-out;
- NLL improves but task performance is flat and speed worsens materially;
- route agreement falls without a compensating held-out win;
- implementation needs kernel changes before an offline simulator shows upside;
- output is not byte-identical in a supposed speed-only A/B.

## 3. Phase A: streaming-aware allocation

Status: starting now.

### 3.1 Question

Can we choose boosted layers/tensors by quality-per-streaming-byte instead of
raw activation energy?

### 3.2 Input data

- `mixed_local_prompt.dat` imatrix:
  - energy share per layer;
  - sensitivity proxy per layer;
  - layer/family dimensions.
- `coding_flash.json` expert profile:
  - route counts;
  - cache hit rates for top-N expert residency;
  - weighted hit rates by layer.
- `_ab/score_*.tsv`:
  - official-continuation quality for already-built variants.
- existing recipes:
  - `coder-iq2`;
  - `coder-q4boost*`;
  - `coder-last6`;
  - `coder-contrast`;
  - `coder-q4boost-sens`.

### 3.3 Model

For each layer:

```
extra_miss_bytes_per_token =
    experts_used_per_token *
    (1 - weighted_cache_hit_rate[layer, cache_n]) *
    (bytes_per_q4_expert - bytes_per_base_expert)
```

Candidate layer scores:

```
energy_efficiency = energy_share / extra_miss_bytes_per_token
sens_efficiency   = sens_share   / extra_miss_bytes_per_token
```

This is intentionally simple. It is a first-order allocator, not a full runtime
simulator.

### 3.4 Expected output

The allocator should produce:

- observed recipe table;
- size estimate;
- streaming delta estimate;
- quality delta where a TSV exists;
- layer ranking by energy, sensitivity, and streaming efficiency;
- candidate layer sets for k = 1, 2, 3, 4, 6, 8, 12.

### 3.5 Gate to build

A new allocation gets a build only if it beats existing choices on at least one
of these axes:

- lower expected streaming delta at same layer count;
- same expected streaming delta with higher sensitivity mass;
- better predicted Pareto point than `hot1..hot4`, `hot6`, `sens6`, `last6`;
- can test a genuinely new hypothesis, not just a one-layer permutation.

## 4. Phase B: route agreement diagnostic

### 4.1 Question

Does 2-bit quantization alter MoE routing enough to explain non-transfer?

### 4.2 Measurement

For each prompt set:

- collect top-6 routed experts under the reference path;
- collect top-6 routed experts under candidate quant path;
- compute:
  - exact top-6 set agreement;
  - top-k overlap;
  - weighted overlap;
  - layer-level instability;
  - rare-expert over/under-selection.

### 4.3 Hypothesis

If route agreement drops in the same layers where NLL/task transfer decouples,
then imatrix alone is optimizing the wrong proxy. This would justify EAQuant-like
route consistency work.

### 4.4 Gate

Do not implement route-stabilizing quantization until a diagnostic shows a
specific unstable layer/family pattern.

## 5. Phase C: dual precision expert residency

### 5.1 Question

Can we keep a universal 2-bit fallback, while using higher precision only when
an expert is cache-resident or predicted to be cache-resident?

### 5.2 Design

Per layer:

- all experts exist in 2-bit;
- selected resident experts also have a Q4 or Q3 copy;
- runtime chooses:
  - resident/hit: high precision;
  - miss/fallback: 2-bit.

### 5.3 Why this is attractive

Static Q4 boost makes a miss more expensive. Dual precision tries to spend extra
precision on hits, where the bytes are already local.

### 5.4 Offline simulator

Before touching DS4 kernels:

- replay expert profile;
- assume cache sizes N in {8,16,32,64,128};
- estimate fraction of selections served high precision;
- estimate bytes added on disk;
- estimate miss path unchanged vs baseline;
- rank resident sets by weighted hit coverage.

### 5.5 Gate

Only implement if the simulator finds a Pareto point where:

- at least 30-50% of weighted selections in target layers can use high precision;
- miss-path bytes do not exceed baseline by more than a small threshold;
- model size increase is below six-layer Q4 boost.

## 6. Phase D: better 2-bit math

### 6.1 IQ2_KT / QTIP-like trellis path

Goal: improve the 2-bit representation itself.

Steps:

1. External proof-of-concept on a small tensor/layer subset.
2. Score official continuations if a runnable artifact exists.
3. Compare against `iq2_xxs`/`q2_k`.
4. Only then port writer/dequant/Metal kernel.

Gate:

- must beat existing IQ2 on NLL at equal or near-equal bpw;
- must not create an unsupported Metal runtime path.

### 6.2 AWQ-lite scaling

Goal: reduce outlier damage before IQ2.

Steps:

1. Use activation stats to rank salient channels.
2. Apply per-channel or group scaling before quantization.
3. Fold inverse scale where runtime can absorb it.
4. Test one family first, likely `w2` or routed output-sensitive path.

Gate:

- NLL improves on official continuation;
- route agreement does not degrade;
- kernel change is bounded and justified.

### 6.3 Rotation/incoherence

Goal: make low-bit quantization easier by spreading outliers.

This is more invasive than AWQ-lite. It should come after we have:

- a known bad layer/family;
- a small reproducible failure case;
- a tensor-local prototype showing better distortion.

## 7. Phase E: expert pruning as compression, not speed magic

The profiling data shows broad routing. Small hot expert sets are not enough.
However, keep154 showed preliminary flat task quality. Treat pruning as:

- a compression experiment;
- a route robustness diagnostic;
- a way to create smaller specialist variants.

Do not treat it as the primary speed strategy until measured runtime proves it.

## 8. Phase F: evaluation matrix

Every serious candidate gets this matrix:

| Axis | Minimum artifact |
|---|---|
| Build provenance | recipe JSON, DS4 commit, ForgeQuant commit |
| Size | actual GGUF bytes plus estimated delta |
| Local fidelity | official-continuation TSV |
| Routing | route agreement report if applicable |
| Task quality | held-out paired eval |
| Speed | warm and cold tokens/sec |
| Streaming | cache size, hit/miss profile, bytes/token estimate |
| Failure notes | unsupported kernels, output mismatch, OS cache confounds |

## 9. Immediate execution checklist

1. Add offline streaming allocator.
2. Run it on current `coder.dat`, `_ab`, and `coding_flash.json`.
3. Identify whether any stream-aware six-layer set differs meaningfully from
   `hot6`, `sens6`, `last6`, and `v2`.
4. If yes, create a prereg for the best new candidate.
5. If no, pivot directly to route agreement and dual precision simulation.

## 10. Decision philosophy

The campaign should prefer boring negative results over exciting weak wins. The
held-out null was useful because it protected us from overfitting. The next
frontier is to make every future build answer a sharper question:

```
Did this improve the low-RAM local inference frontier, or did it only move a
proxy metric?
```
