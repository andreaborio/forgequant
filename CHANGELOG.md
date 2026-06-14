# Changelog

All notable changes to forgequant are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

This project does not yet tag releases, so everything to date lives under
[Unreleased]. Dates are the commit dates on `main`; see the
[full history](https://github.com/andreaborio/forgequant/commits/main) for detail.

## [Unreleased]

### Added

- **Config-driven asymmetric quantization** for DeepSeek-V4-Flash — recipes
  (`recipes/*.json`) declare per-tensor-family quant types, an imatrix source, and an
  optional per-layer expert boost; `forgequant.py` resolves them into exact
  `deepseek4-quantize` / `ds4 --imatrix-dataset` / splicer commands and writes a
  manifest. _(2026-06-09)_
- **Activation-path tooling** — `paths` (per-layer/per-expert heatmap), `suggest`
  (boost proposal + size delta), `.dat` energy aggregation, and benchmark-calibrated
  imatrices. _(2026-06-09)_
- **benchy as a pinned, contract-based dependency** — addressed only through benchy's
  `api.py` (`API_VERSION`); `benchmarks.lock.json` pins each benchmark to an upstream
  dataset commit + content hash, with a legacy fallback when `api.py` is absent. _(2026-06-10)_
- **`reuse` — incremental re-quantize** — copy byte-identical unchanged tensors from a
  prior build with the same imatrix; regenerate only the boosted layers (~85% less
  work), via ds4's `deepseek4-quantize --reuse`. _(2026-06-10)_
- **Contrastive boost + brain-map diff** — `boost.mode: contrast` selects
  domain-distinctive layers against a baseline imatrix; the UI renders the divergence;
  the running job re-attaches across UI restarts. _(2026-06-10)_
- **`coder-q4boost-v2`** — capture-driven refinement of the coder boost layer set. _(2026-06-11)_
- **MoPEQ sensitivity boost mode** — `boost.mode: sensitivity` ranks boost layers by a
  Hessian-trace proxy instead of activation energy (recipe `coder-q4boost-sens`). _(2026-06-13)_
- **Expert-profile driver** (`expert_profile_drive.py`) — measures coding-expert
  concentration via ds4 `--expert-profile`: LRU cache-hit curves over the 256-expert
  pool. _(2026-06-13)_
- **Web dashboard** (`forge_ui.py`) — recipe builder, build/quantize/imatrix/capture/
  splice actions with live per-tensor/per-layer progress, an interactive 43×256
  brain-map, and a runs browser.

### Changed

- **benchy is now an external dependency, not a vendored git submodule.** forgequant
  locates it via `$BENCHY_DIR`, else a `./benchy` checkout, else `~/benchy` — keeping
  the tree free of an embedded clone of another repo. The `api.py` contract and the
  fallback search order are unchanged.
- Working docs (`HANDOFF*`, `RESEARCH_*`, `substack-post*`, held-out runbooks) kept
  local-only via `.gitignore`; benchmark-calibration provenance under `bench/runs/`
  is tracked. _(2026-06-13)_

### Research notes (committed, frozen)

- Pre-registrations live alongside the code as `PREREG_*.md` — locked before measuring
  (cache-size sweep and streaming I/O-flag A/B). They are deliberately immutable.

[Unreleased]: https://github.com/andreaborio/forgequant/commits/main
