# Decision: deprecate benchmark-derived coder.dat

Date: 2026-06-18

## Decision

`coder.dat` is no longer an active calibration source for new ForgeQuant/DS4
research. It was moved out of the active model directory and into:

```text
/Users/chinaski/Beep/ds4-models/quarantine_overfit_20260618/
```

Quarantined files:

- `coder.dat`
- `coder.dat.fqstats.json`
- `coder-q4boost_corpus.txt`

## Reason

The coding imatrix was created from benchmark-style coding data and then used to
select/validate coding benchmark improvements. The held-out campaign showed that
the apparent improvements did not generalize: benchmark-local wins collapsed to
flat performance on other benchmark distributions.

The correct interpretation is overfit calibration, not a robust local-AI
optimization.

## Consequences

- Do not create new recipes from `coder.dat`.
- Do not use `coder.dat` layer rankings as evidence for a frontier claim.
- Existing score files can remain as historical evidence, but they are
  exploratory only.
- `forge_streaming_alloc.py` now refuses `coder.dat` by default unless
  `--allow-overfit-coder-dat` is passed for historical reproduction.

## Replacement path

The next valid imatrix must be one of:

- mixed-domain, benchmark-disjoint, and held-out from the eval suite;
- live-neutral usage capture, not benchmark prompts;
- explicit domain-specialist data with a matching out-of-domain negative
  control and no claim of general coding improvement.

For low-RAM DS4 work, the next research loop should start with data hygiene:

1. Build a benchmark-disjoint `mixed_local.dat`.
2. Run the streaming-aware allocator only on that source.
3. Compare recommendations against general and task-specific profiles.
4. Promote no recipe without held-out transfer.

