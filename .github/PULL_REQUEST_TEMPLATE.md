<!-- Thanks for contributing to forgequant! Keep PRs small and focused. -->

## What & why

<!-- One or two sentences: what does this change and why. Link any related issue. -->

## Type of change

- [ ] Bug fix
- [ ] New / changed recipe (`recipes/*.json`)
- [ ] Feature (CLI command, imatrix analysis, UI, benchy bridge)
- [ ] Docs only
- [ ] Refactor / chore

## Checklist

- [ ] `make check` passes locally (`compileall` + `test_forge.py`)
- [ ] No new third-party dependencies (forgequant is stdlib-only; numpy stays optional)
- [ ] If I touched the CLI or recipe format, I updated `README.md` / `ARCHITECTURE.md`
- [ ] If I added a recipe, it loads (`python3 forgequant.py show <recipe>`) and uses only producible quant types (`iq2_xxs`, `q2_k`, `q4_k`, `q8_0`)
- [ ] I did **not** modify frozen research artifacts (`PREREG_*.md`, `bench/runs/*` provenance)

## Notes for reviewers

<!-- Anything non-obvious: a tricky edge case, a benchy submodule bump, a manifest format change, etc. -->
