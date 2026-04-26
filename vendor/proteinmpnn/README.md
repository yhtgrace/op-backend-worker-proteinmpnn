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

### `--score_as_log_likelihood` (default `0`)

When set to `1`, `protein_mpnn_run.py` emits **total log-likelihood over the loss mask** instead of the upstream **mean NLL per residue**:

```
score = -mean_NLL * mask.sum(-1)
```

Applied to both `score` (loss mask = `mask * chain_M * chain_M_pos`, i.e. designed residues only) and `global_score` (loss mask = `mask`, i.e. all valid residues). Larger / closer to zero is better.

When the flag is `0` (default), upstream behavior is preserved.

Touched four call sites of `_scores(...)`:
- the per-batch loop inside the `score_only` branch (npz output)
- the pre-loop "native sequence" computation in the generate (else) branch (drives the first `>` FASTA header)
- the per-sample computation inside the temperature/batch loop in the generate branch (drives per-design FASTA headers)
- the argparse block — new flag declaration

Edge case: when the loss mask is empty (`mask.sum(-1) == 0`), upstream's `_scores` already returns `nan` via divide-by-zero. Our multiplication preserves the `nan`, which is the intended semantic ("no log-likelihood is defined").
