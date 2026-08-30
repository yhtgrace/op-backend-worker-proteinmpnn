"""Score cache key (``params_id``) + storage-key builders — the cross-repo contract.

Design A (issue #337): a score result is content-addressed by ``hash{query_id, seed}``
only — the model variant lives in ``model_id`` (the key path), and chains/fixed are
always inferred from X (subsumed by ``query_id``), so neither is in the hash.

``params_id`` / ``canonicalize_params`` MUST stay byte-identical to the Go builder in
``backend-service-embeddings/pkg/embed/score_result.go`` (the service recomputes the
key on read). Canonicalization: pre-format every NUMBER as a string (int→str,
float→"%.6f"), leave bool/null/str native, sort keys, md5 the compact JSON — plain
JSON numbers diverge across Go/Python, so stringifying is what makes the hash
reproducible. Golden vectors are pinned in ``tests/test_params_id.py`` and the Go
``params_id_test.go``.

Storage keys (model_id is the fully-qualified variant id):
- score:    ``sequences/{model_id}/{params_id}/{md5(seq)[:6]}/{md5(seq)[6:]}/score``
- generate: ``sequences/{model_id}/{job_id}/{start_index+i}/generate``

The legacy ``SequenceResult``/``GenerateResult`` (modelcore) are gone; under protwork,
output keys are set via ``Output.key`` using these builders (see score.py/generate.py).
The score payload bytes stay ``"{sequence},{score}"`` (the Go reader + SDK CSV parser
depend on it).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def _preformat(v: Any) -> Any:
    """Recursively stringify every number; leave bool/null/str/containers."""
    # bool must be checked before int — bool is a subclass of int in Python.
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return format(v, ".6f")
    if isinstance(v, list):
        return [_preformat(x) for x in v]
    if isinstance(v, dict):
        return {k: _preformat(x) for k, x in v.items()}
    return v  # None, str


def canonicalize_params(params: dict) -> str:
    """Canonical JSON string that gets hashed (exposed for debugging/tests)."""
    return json.dumps(_preformat(params), sort_keys=True, separators=(",", ":"))


def params_id(params: dict) -> str:
    """md5 hex of the canonical param encoding."""
    return hashlib.md5(canonicalize_params(params).encode()).hexdigest()


def score_params_id(query_id: str, seed: int) -> str:
    """Content-address prefix for a score result: ``hash{query_id, seed}`` (Design A).

    Built from the raw request's ``query_id`` plus the forced score ``seed``. No model
    variant (it's in ``model_id``) and no chains/fixed (inferred from X).
    """
    return params_id({"query_id": query_id, "seed": seed})


def sequence_hash(sequence: str | bytes) -> str:
    """md5 hex of a sequence — matches the legacy ``Result.get_sequence_hash`` + Go reader."""
    if isinstance(sequence, str):
        sequence = sequence.encode()
    return hashlib.md5(sequence).hexdigest()


def score_key(model_id: str, params_id_: str, sequence: str) -> str:
    """``sequences/{model_id}/{params_id}/{md5(seq)[:6]}/{md5(seq)[6:]}/score``."""
    h = sequence_hash(sequence)
    return f"sequences/{model_id}/{params_id_}/{h[:6]}/{h[6:]}/score"


def generate_key(model_id: str, job_id: str, index: int) -> str:
    """``sequences/{model_id}/{job_id}/{index}/generate`` (index = start_index + i)."""
    return f"sequences/{model_id}/{job_id}/{index}/generate"
