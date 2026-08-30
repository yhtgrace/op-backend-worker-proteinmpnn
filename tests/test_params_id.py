"""Golden-vector tests for the score cache key — the cross-repo contract.

``params_id`` MUST stay byte-identical to the Go builder in
``backend-service-embeddings/pkg/embed/score_result.go`` (the service recomputes the
key on read). Design A: the hash covers ONLY ``{query_id, seed}`` — no version tag, no
model variant (it's in ``model_id``), no chains/fixed (inferred from X). If you change
the canonicalization or the encoded set, update BOTH repos and regenerate these hashes.
"""

import hashlib

import pytest

from proteinmpnn_worker.results import (
    canonicalize_params,
    generate_key,
    params_id,
    score_key,
    score_params_id,
    sequence_hash,
)

# {query_id, seed} -> expected md5 (shared with Go params_id_test.go)
GOLDEN = [
    ("QUERY-UUID-1", 42, "d650f832dd957b428c89b9308e3ed172"),
    ("abc-123", 0, "1a684b8c593a1a3d5b21938637c7a043"),
    ("QUERY-UUID-1", 7, "5b64cf50a6f60933e8b93c1cb73e2099"),
]


@pytest.mark.parametrize("query_id,seed,expected", GOLDEN)
def test_score_params_id_golden(query_id, seed, expected):
    assert score_params_id(query_id, seed) == expected


def test_canonicalize_stringifies_numbers():
    # int seed -> "42"; str query_id native; sorted keys; compact separators.
    assert canonicalize_params({"query_id": "q", "seed": 42}) == '{"query_id":"q","seed":"42"}'


def test_params_id_key_order_independent():
    a = params_id({"query_id": "q", "seed": 1})
    b = params_id({"seed": 1, "query_id": "q"})
    assert a == b


def test_params_id_changes_with_query_or_seed():
    base = score_params_id("q", 42)
    assert base != score_params_id("q", 43)
    assert base != score_params_id("q2", 42)


def test_sequence_hash_is_md5():
    assert sequence_hash("ACDEFG") == hashlib.md5(b"ACDEFG").hexdigest()
    assert sequence_hash("ACDEFG") == sequence_hash(b"ACDEFG")  # str/bytes equivalent


def test_score_key_format():
    h = hashlib.md5(b"ACDEFG").hexdigest()
    assert (
        score_key("proteinmpnn_v_48_020", "PID", "ACDEFG")
        == f"sequences/proteinmpnn_v_48_020/PID/{h[:6]}/{h[6:]}/score"
    )


def test_generate_key_format():
    assert generate_key("proteinmpnn_v_48_020", "job-1", 3) == (
        "sequences/proteinmpnn_v_48_020/job-1/3/generate"
    )
