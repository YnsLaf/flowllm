# Release checklist

Kurz für Younes: Bitte erst veröffentlichen, wenn die Mac-Messung erneut stimmt. Entscheide PyPI-Name und Lizenz, prüfe die Checkliste und merge den PR erst danach.

- [ ] Pick a PyPI distribution name and verify it is free. `flowllm` is already used by another project. Update `[project].name` and the `[mac]` self-reference.
- [ ] Pick a license and add `LICENSE` plus the `license` field in `pyproject.toml`. MIT and Apache-2.0 are common choices; llama.cpp is MIT.
- [ ] On the Mac, run `flowllm doctor`, `flowllm selftest --quick`, then `flowllm selftest --big moe` with large apps closed. Update README evidence if the report changes.
- [ ] Review README figures against `docs/progress.md` and the linked evidence.
- [ ] Check the parallel speed, download, preparation, and chart work is merged or deliberately deferred.
- [ ] Make the repository public only after confirming the result.
- [ ] Run `python -m build && twine check dist/*`, upload to TestPyPI, then test a fresh-venv install before PyPI.
- [ ] Tag `v0.1.0`, push tags, and create GitHub release notes from `CHANGELOG.md`.
- [ ] Optional public posts must use only README measurements.
