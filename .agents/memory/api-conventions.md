# API Conventions

## ProteinMPNN Position Indexing Contract

- Position-based inputs must be chain-local, 1-indexed, and bounded by parsed chain lengths from `results/<id>/parsed_pdbs.jsonl`.
- Authoritative chain lengths are derived from `seq_chain_<chain_id>` fields emitted by `parse_multiple_chains.py`.
- `fixed_positions` and `tie_positions` must align with `chains_to_design` length and chain order.
- User-provided out-of-range positions raise `ValueError` with chain id, chain length, and offending positions.
- Auto-detected `fixed_positions` are drift-tolerant: out-of-range positions are dropped with warning logs.
- Zero-indexed positions are not supported; callers must provide 1-indexed positions.
- During postprocess for generated outputs, designed chain sequences are restored to original query-chain length by aligning parsed chain sequences inside original chain sequences and reinserting any trimmed terminal residues.

## CLI Flag Wiring

- Per-position omit AA file flag is `--omit_AA_jsonl` (singular `AA`).
- PSSM file flag is `--pssm_jsonl` (not `--bias_by_res_jsonl`).
