# backend-worker-proteinmpnn

ProteinMPNN inverse-folding worker: a protein backbone goes in, sequences come out.
Serves two operations — **`score`** (per-variant log-likelihood of candidate sequences
against the structure) and **`generate`** (sample sequences for X-masked positions).

Built on **`protwork`** (`InferenceRouter` + `InferenceMethod`, served over **LitServe**
via `protwork.serve`), running ProteinMPNN **natively in-process** (no subprocess) from
the vendored `protein_mpnn_utils` (MIT, dauparas/ProteinMPNN). It replaces the legacy
`modelcore` + Triton worker that shelled out to `protein_mpnn_run.py`.

## Architecture

- `model/router.py` — `ProteinMPNNRouter(InferenceRouter)`; `setup()` loads the single
  `MODEL_ID` variant and registers the methods. **One variant per deployment** (esm/esmc
  convention): `MODEL_ID` is a fully-qualified id (`proteinmpnn_v_48_020`,
  `solublempnn_v_48_010`, `proteinmpnn_ca_v_48_002`, …); the request's `model_id` is not
  used for variant selection.
- `model/score.py`, `model/generate.py` — the two `InferenceMethod`s; `model/base.py` —
  shared preprocessing (fetch structure → parse → autodetect designable → featurize).
- `native.py` — in-process inference over the vendored model; `weights.py` — variant
  loading from a local dir or S3 mirror; `conditioning.py` / `indexing.py` — conditioning
  dicts + validation; `results.py` — `params_id` + storage keys; `schemas.py` — request
  schemas.
- `main.py` — `protwork.serve` entrypoint at `/v2/models/<MODEL_ID>/infer`.

## How it works (old → new)

Same four-stage lifecycle, different mechanics: the old worker was a
`modelcore.AbstractModel` on Triton that **shelled out to `protein_mpnn_run.py` + helper
scripts** (weights reloaded per request, JSONL round-trips, in-place arg mutation); the new
worker is a `protwork.InferenceRouter` running ProteinMPNN **natively in-process**. Summary
first, details below.

| Stage | Old (`modelcore.AbstractModel` + Triton) | New (`protwork.InferenceRouter` + LitServe) |
|---|---|---|
| [setup](#setup) | trivial — the subprocess loaded weights every request | load the `MODEL_ID` variant onto the device once |
| [preprocess](#preprocess) | fetch → write PDB → `parse_multiple_chains` **subprocess** → X auto-detect (**mutates args in place**) → `assign_fixed_chains`/`make_*_dict` **subprocesses** → omit/bias/pssm JSONL | `load_complex` → `validate_backbone` → native `parse_PDB` → autodetect (derived, not mutated) → `build_features` (in-process) |
| [compute · score](#compute--score) | `protein_mpnn_run.py --score_only` **subprocess** → read `.npz` | `native.score_sequences` — dedicated `Generator(42)` decode order → forward → total-LL |
| [compute · generate](#compute--generate) | `protein_mpnn_run.py` **subprocess** → read `seqs/*.fa` | `native.generate` — `sample`/`tied_sample` → forward → total-LL |
| [postprocess · score](#postprocess--score) | `SequenceResult.build_key` (modelcore `Result`) | `ScoreOutput` + `score_key` (content-addressed by `params_id`) |
| [postprocess · generate](#postprocess--generate) | parse FASTA, mutate the complex per chain, `GenerateResult` | `assemble_full_sequence` (restore + `:`-join) → `ScoreOutput` + `generate_key` |
| serving / output | Triton (`config.pbtxt`, `TritonPythonModel`) + modelcore writer + `FSSpecVectorStore` | `protwork.serve`/LitServe + `OffloadMiddleware` + `FSSpecStore`; both emit completion CloudEvents |

### setup
- **Old:** trivial — the handler held no model in memory; each request's subprocess `torch.load`ed the checkpoint from the cloned `ProteinMPNN/*_model_weights/` and rebuilt the model.
- **New:** `ProteinMPNNRouter.setup()` resolves `MODEL_ID` → variant (`parse_model_id`), loads that one checkpoint via `WeightStore` onto the device (held for the process lifetime), and registers the `score`/`generate` methods.
- *Files:* [`model/router.py`](src/proteinmpnn_worker/model/router.py) (`ProteinMPNNRouter.setup`), [`weights.py`](src/proteinmpnn_worker/weights.py) (`WeightStore.get`), [`schemas.py`](src/proteinmpnn_worker/schemas.py) (`parse_model_id`), [`main.py`](main.py) (`serve`).

### preprocess
Shared by score and generate; the difference is only whether designable positions are *required* (generate) or *optional* (score).
- **Old:** `ProteinMPNNArgs.from_kwargs` → fetch the structure (fsspec, `.npz`→`.cif` rewrite) → `MolecularComplex.from_filepath` → `make_pdb_string` to a temp PDB → **subprocess** `parse_multiple_chains.py` → `parsed_pdbs.jsonl`; `_parse_query_model_defaults` reads it, detects X residues, and **writes `chains_to_design`/`fixed_positions` back onto the args**; validate via `indexing.py`; **subprocesses** `assign_fixed_chains.py`/`make_fixed_positions_dict.py`/`make_tied_positions_dict.py` emit `*_pdbs.jsonl`; omit/bias/pssm written to JSONL.
- **New:** `base.load_complex` (same fetch/rewrites) → `base.validate_backbone` (CA-only/full vs the variant) → `base.parsed_from_complex` (native `parse_PDB`, no subprocess) → `base.autodetect_designable` (returns chains/fixed; the immutable request is never mutated) → `base.build_features`: `conditioning.py` builds the same dicts in-process and `native.featurize` (`tied_featurize`) produces the model tensors. Returns `(StructureData([feat]), state)`.
- *Files:* method entry [`model/score.py`](src/proteinmpnn_worker/model/score.py) / [`model/generate.py`](src/proteinmpnn_worker/model/generate.py) (`.preprocess`); shared steps in [`model/base.py`](src/proteinmpnn_worker/model/base.py) (`load_complex`, `validate_backbone`, `parsed_from_complex`, `autodetect_designable`, `build_features`); [`native.py`](src/proteinmpnn_worker/native.py) (`parse_pdb`, `featurize`), [`conditioning.py`](src/proteinmpnn_worker/conditioning.py), [`indexing.py`](src/proteinmpnn_worker/indexing.py); envelope shim in [`model/router.py`](src/proteinmpnn_worker/model/router.py) (`_normalize_envelope`).

### compute · score
- **Old:** builds a `protein_mpnn_run.py --score_only 1 --path_to_fasta <candidates> --score_as_log_likelihood 1` command, runs it as a **subprocess**, reads `score_only/{name}_fasta_i.npz["score"]`.
- **New:** `native.score_sequences(model, feat, sequences, seed=42)` — per candidate: overwrite `S`, draw the decode order from a dedicated `Generator(42)` (deterministic, concurrency-safe), `model(...)` forward, `total_LL = -_scores·mask.sum`. Returns `list[float]`.
- *Files:* [`model/score.py`](src/proteinmpnn_worker/model/score.py) (`ScoreMethod.compute`) → [`native.py`](src/proteinmpnn_worker/native.py) (`score_sequences`).

### compute · generate
- **Old:** `protein_mpnn_run.py --num_seq_per_target N --sampling_temp T --seed S` **subprocess** → parse `seqs/{name}.fa`.
- **New:** `native.generate(...)` — reseed, then per sample: `model.sample`/`tied_sample` → forward with the sampled decode order → total-LL; reassemble designed chains with `/`. Returns `list[GeneratedSample]`.
- *Files:* [`model/generate.py`](src/proteinmpnn_worker/model/generate.py) (`GenerateMethod.compute`) → [`native.py`](src/proteinmpnn_worker/native.py) (`generate`, `_reassemble_chains`).

### postprocess · score
- **Old:** one `SequenceResult` per candidate; `build_key` → `sequences/{model_id}/{prefix}/{md5(seq)[:6]}/{md5(seq)[6:]}/score`; payload `"{seq},{score}"`.
- **New:** one `ScoreOutput(name="score", data=<scores>, sequences=…, key=[score_key(model_id, params_id, seq)])`; `params_id = hash{query_id, 42}`; same payload bytes; keyed per candidate via `items()` for offload.
- *Files:* [`model/score.py`](src/proteinmpnn_worker/model/score.py) (`ScoreMethod.postprocess`), [`results.py`](src/proteinmpnn_worker/results.py) (`score_params_id`, `score_key`, `sequence_hash`).

### postprocess · generate
- **Old:** parse the FASTA, split designed chains, `restore_designed_sequence_to_original_length`, mutate the `MolecularComplex` per chain, `":".join` sorted chains; `GenerateResult` with `prefix = {job_id}/{start_index+i}`.
- **New:** `assemble_full_sequence` (rebuilds from originals each sample — no in-place mutation — restores trimmed termini, `:`-joins sorted chains) → `ScoreOutput(name="generate", key=[generate_key(model_id, job_id, start_index+i)])`.
- *Files:* [`model/generate.py`](src/proteinmpnn_worker/model/generate.py) (`GenerateMethod.postprocess`, `assemble_full_sequence`), [`indexing.py`](src/proteinmpnn_worker/indexing.py) (`restore_designed_sequence_to_original_length`), [`results.py`](src/proteinmpnn_worker/results.py) (`generate_key`).

## Run

```bash
DEVICE=cpu MODELS_DIR=./ProteinMPNN python main.py   # serve locally on CPU
```

Key env vars: `MODEL_ID` (the variant), `MODELS_DIR` (weights root: local clone or
`s3://…`), `ARTIFACTS_DIR` (structure store), `OUTPUT_DIR` (offload store), `DEVICE`,
`PORT`, `K_SINK`.

## Tests

```bash
pixi run -e dev python -m pytest -q                # full suite (~30 s — includes slow, needs the clone)
pixi run -e dev python -m pytest -q -m "not slow"  # fast loop (~8 s)
```

Inference/weights-dependent tests **skip** when the ProteinMPNN clone (weights + example
structures) is absent, so the contract/unit tests run anywhere.

| File | Covers |
|---|---|
| `test_params_id` | cross-repo `params_id` hash golden vectors + `score_key`/`generate_key` |
| `test_schemas` | `model_id` parsing/aliases/validity + the score/generate arg rejections |
| `test_conditioning` | inlined conditioning builders **vs the real upstream helper scripts** (byte-identical) |
| `test_indexing` | position normalization/validation + restore-to-original-length |
| `test_backbone_validation` | CA-only vs full-backbone vs model mismatch (error/warn) |
| `test_weights` | variant→path mapping, per-family loading, cache identity |
| `test_native_parity` | 6MRR score+generate vs a committed golden + determinism |
| `test_score_method` / `test_generate_method` | method e2e: storage-key + payload contract, determinism, requires-X, multichain assembly |
| `test_router` | dispatch + legacy-envelope shim + e2e through the router |
| `test_native_examples` *(slow)* | conditioning matrix on real structures — multichain / fixed / tied / homooligomer / bias correctness + determinism |
| `test_e2e_goldens` *(slow)* | full-router replay of committed goldens (legacy `INPUT0` → dispatch → offload key + payload) — the request/response wiring the method tests skip |

### What's validated against upstream — and what isn't

- **Conditioning logic — exact:** `test_conditioning` runs the *real* upstream helper scripts and asserts byte-identical dicts.
- **Model code — verbatim:** `protein_mpnn_utils.py` is vendored unmodified, so native *is* upstream's model.
- **Numerics — cross-checked once, then regression:** native was reconciled against the upstream run-script *and* upstream's committed recorded outputs at golden-generation time; the committed tests then assert native vs our golden + determinism. **Exact value-parity vs the run-script is not feasible** (it seeds the global RNG *before* model construction — a decode order a long-lived worker can't reproduce), so the example matrix is **property-based** (tied identical, fixed retained, bias enrichment, …), not value-parity.
- **End-to-end wiring — self-golden regression:** `test_e2e_goldens` replays `tests/data/e2e_goldens.json` through the whole router in-process (envelope shim → dispatch → key + `"{seq},{score}"` payload), asserting the **storage key byte-exact** (the Go reader's contract) and the score value under tolerance. The goldens are self-generated by this same native path (`tests/tools/gen_e2e_goldens.py`) — a regression lock on the worker's own wiring, not upstream parity. The same JSON is what a later HTTP replay against the running worker checks.
- **Not covered:** comparison to the legacy/deployed worker (can't match exactly for the same RNG reason; a same-band sanity check belongs in a dev-cluster e2e).

## Request arguments

Reference for every argument accepted by `score`/`generate` — what it does, how it's
used, REST/SDK reachability, and the rationale. Keep in sync with `schemas.py`.

### Design A contract (issue #337)

Variant (`model_name`/`ca_only`/`soluble`) is the **deployment** (`MODEL_ID`), not a
per-request arg. `chains_to_design` / `fixed_positions` are **always inferred from
X-masked residues** in the query and **rejected** if passed (both ops). `score` is
**deterministic + cacheable** (seed forced to 42, no sampling, no backbone noise;
content-addressed by `params_id = hash{query_id, seed}`). `generate` is **stochastic**
(job_id-keyed, not cached); it accepts the sampling/conditioning args + a per-batch seed.

### REST vs SDK surface

The dispatcher's REST struct (`backend-service-embeddings` `ProteinMPNNArgs`) exposes the
**full** surface. The Python SDK (`ProteinMPNNModel.generate`) exposes only `query`,
`design`, `num_samples`, `temperature`, `seed` (`score()` not yet implemented). So the
conditioning args below are **REST-only** today.

### `score`

Accepts `query_path`, `query_id` (required), `sequences` (required) + `model_id`/`id`/
`job_id` metadata. Anything that could change the score is fixed or inferred.

| Arg | Status | Notes |
|---|---|---|
| `query_path` | used | the structure |
| `query_id` | used (required) | `params_id = hash{query_id, 42}` cache prefix |
| `sequences` | used (required) | candidates scored against the structure; multichain candidates are `:`-delimited per chain — the delimiter is stripped for the model input but kept raw in the key/payload. ProteinMPNN joins chains natively (`residue_idx` +100 offset, no spacer) — there is no linker |
| `model_id` | ignored | variant = deployment |
| `id`, `job_id` | metadata | not in the score key (keys by `params_id`) |
| `seed` | forced to 42 | request value ignored (determinism/caching) |
| `n_sequences`, `start_index` | dropped | batch controls; meaningless for score |
| `chains_to_design`, `fixed_positions` | rejected | inferred from X — "mark designable positions with X" |
| `temperature`, `backbone_noise`, `omit_aas_*`, `aa_bias_*`, `pssm*`, `tie_positions` | rejected | generate-only sampling params |
| *(unknown keys)* | dropped | forward-compat |

### `generate`

| Arg | Status | What it does |
|---|---|---|
| `query_path` | used (required) | the structure |
| `query_id` | accepted, unused | dispatcher prompt reference (structure from `query_path`) |
| `model_id` | ignored | variant = deployment |
| `job_id` | used | `generate_key(model_id, job_id, start_index+i)` prefix |
| `start_index` | used | per-sample index (dispatcher bumps it for distinct keys/seeds) |
| `id` | metadata | logging |
| `n_sequences` | used | number of samples (Phase 9: align with input-unit count) |
| `temperature` | used | sampling temperature |
| `seed` | used | dispatcher-assigned (random base unless pinned) |
| `omit_aas_global` | used | forbid AAs everywhere, e.g. `["C"]`. **Default `"X"`**; passing a list *replaces* the X omission (X becomes allowed) |
| `omit_aas_per_chain_position` | used | forbid AAs at specific positions per chain |
| `aa_bias_global` | used | global per-AA logit bias |
| `aa_bias_per_position` | used | per-position per-AA logit bias |
| `pssm`, `pssm_multi`, `pssm_threshold`, `pssm_log_odds`, `pssm_bias` | used | PSSM-guided sampling |
| `tie_positions` | used | tie positions across chains (symmetric design) → `tied_sample` |
| `chains_to_design`, `fixed_positions` | rejected | inferred from X (Design A) |
| `backbone_noise` | rejected | never functioned in the legacy worker (fixed at 0); unsupported |
| `probabilities_output_mode` | rejected | conditional/unconditional/per-position probability *matrices* — a distinct operation, never wired; would be its own `InferenceMethod` |
| *(unknown keys)* | dropped | forward-compat |

**Legacy parity:** `omit_aas_*`, `aa_bias_*`, `pssm*`, `tie_positions`, `seed`,
`temperature` were forwarded by the legacy worker (worked). `backbone_noise` and
`probabilities_output_mode` were accepted but never forwarded (dead) — so rejecting them
is a no-op, not a regression.

### Future considerations

- **Args specifiable by the query** (e.g. `tie_positions` — symmetry can be expressed in
  the query/prompt) may be dropped from the request surface and inferred, like
  `chains_to_design`/`fixed_positions`.
- **Generic sampling args** not specific to ProteinMPNN (`aa_bias_*`, `pssm*`, arguably
  `omit_aas_*`/`backbone_noise`) may move into a **shared cross-model sampling feature**
  rather than per-worker fields. Kept for now (REST-only, not in the SDK).
- **`backbone_noise`** could be supported *for generate only* (safe — generate is
  uncached) if a use case appears; rejected for now.
