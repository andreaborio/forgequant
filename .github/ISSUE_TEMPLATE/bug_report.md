---
name: Bug report
about: Something in forgequant behaves incorrectly
title: "[bug] "
labels: bug
---

**What happened**
<!-- A clear description. Paste the exact command and the error/output. -->

**Recipe**
<!-- The recipe name or the relevant `recipes/<name>.json` (redact local paths if needed). -->

**Expected**
<!-- What you expected instead. -->

**Environment**
- forgequant commit: `git rev-parse --short HEAD` →
- Python version: `python3 --version` →
- OS:
- ds4 commit (if the failure is in quantize/imatrix/splice): `git -C $DS4_DIR rev-parse --short HEAD` →
- `DS4_DIR` / `MODELS_DIR` set? (y/n)

**Triage**
- [ ] Reproduces with `python3 forgequant.py show <recipe>` (recipe resolution only, no ds4 needed)
- [ ] `make check` passes on a clean checkout
- [ ] The failure is in forgequant's orchestration, not inside ds4's quantizer (if unsure, attach the full `runs/` log)
