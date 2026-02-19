# API Conventions

## ProteinMPNN Position Indexing Contract

- Position-based inputs must be chain-local, 1-indexed, and bounded by parsed chain lengths from `results/<id>/parsed_pdbs.jsonl`.
- Authoritative chain lengths are derived from `seq_chain_<chain_id>` fields emitted by `parse_multiple_chains.py`.
- `fixed_positions` and `tie_positions` must align with `chains_to_design` length and chain order.
- User-provided out-of-range positions raise `ValueError` with chain id, chain length, and offending positions.
- Auto-detected `fixed_positions` are drift-tolerant: out-of-range positions are dropped with warning logs.
- Compatibility conversion is accepted for zero-based indices when all provided positions for a chain are in `0..L-1`; converted to 1-based with warnings.

## CLI Flag Wiring

- Per-position omit AA file flag is `--omit_AA_jsonl` (singular `AA`).
- PSSM file flag is `--pssm_jsonl` (not `--bias_by_res_jsonl`).
