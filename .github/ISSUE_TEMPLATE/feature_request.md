---
name: Feature request
about: Propose a new capability or a recipe
title: "[feat] "
labels: enhancement
---

**The problem**
<!-- What can't you do today, or what's awkward? -->

**Proposed shape**
<!-- A CLI command, a recipe field, an imatrix analysis, a UI affordance? Sketch the interface. -->

**Stays in scope?**
forgequant is a thin, stdlib-only orchestrator over ds4 for DeepSeek-V4-Flash.
- [ ] No new third-party dependency required
- [ ] Doesn't reimplement work that belongs in ds4 (quantizer) or benchy (benchmarks)
- [ ] If it needs a new quant type, that type is producible by `deepseek4-quantize` (`iq2_xxs`, `q2_k`, `q4_k`, `q8_0`)
