# Vendored ProteinMPNN

## Source

- Upstream: <https://github.com/dauparas/ProteinMPNN>
- Pinned commit: `8907e6671bfbfc92303b5f79c4b5e6ce47cdef57`

This pin must match the `git checkout` in `[tool.pixi.tasks].run` and `[tool.pixi.feature.dev.tasks].dev` in `pyproject.toml`.

## Why we vendor

The pixi `run` / `dev` tasks clone ProteinMPNN at container start. We overlay the files in this directory on top of the cloned tree (`cp vendor/proteinmpnn/protein_mpnn_run.py ProteinMPNN/...`) so we can ship small, well-scoped patches without forking the upstream repo.

## How to refresh

1. Fetch the new file at the new pinned commit:
   ```
   curl -L https://raw.githubusercontent.com/dauparas/ProteinMPNN/<new-commit>/protein_mpnn_run.py \
     -o vendor/proteinmpnn/protein_mpnn_run.py
   ```
2. Re-apply the patches enumerated below.
3. Bump the commit pin in this README and in `pyproject.toml`'s two `git checkout` lines together.

## Patches

(none yet — the file in this directory is byte-identical to the pinned upstream commit)
