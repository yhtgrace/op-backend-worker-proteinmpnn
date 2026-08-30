"""Phase 7: ProteinMPNNRouter dispatch + legacy-envelope shim + end-to-end smoke."""

import json
from pathlib import Path

import pytest

from proteinmpnn_worker.model.router import ProteinMPNNRouter

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parent.parent
DATA = str(ROOT / "tests" / "data")
CKPT = ROOT / "ProteinMPNN" / "vanilla_model_weights" / "v_48_020.pt"


# ---- envelope shim (no model needed) ---------------------------------------

def test_normalize_legacy_envelope():
    legacy = {
        "INPUT0": [
            json.dumps({
                "output_type": "score", "query_id": "Q1", "query_path": "q.cif",
                "sequences": ["MKT"], "model_name": "v_48_010", "soluble_model": True,
            })
        ]
    }
    norm = ProteinMPNNRouter._normalize_envelope(legacy)
    assert norm["type"] == "score"
    assert norm["model_id"] == "solublempnn_v_48_010"
    assert norm["query_id"] == "Q1" and norm["sequences"] == ["MKT"]
    assert "output_type" not in norm and "model_name" not in norm


def test_normalize_legacy_envelope_defaults_to_vanilla():
    legacy = {"INPUT0": [json.dumps({"output_type": "generate", "query_path": "q.cif"})]}
    norm = ProteinMPNNRouter._normalize_envelope(legacy)
    assert norm["type"] == "generate" and norm["model_id"] == "proteinmpnn_v_48_020"


def test_normalize_native_envelope_passthrough():
    native = {"type": "score", "query_path": "q.cif", "model_id": "proteinmpnn_v_48_020"}
    assert ProteinMPNNRouter._normalize_envelope(native) is native


def test_normalize_rejects_unknown_envelope():
    with pytest.raises(ValueError, match="missing 'type'"):
        ProteinMPNNRouter._normalize_envelope({"foo": 1})


# ---- end-to-end through the router -----------------------------------------

pytestmark = pytest.mark.skipif(not CKPT.exists(), reason="ProteinMPNN weights not present")


@pytest.fixture(scope="module")
def router():
    from proteinmpnn_worker import config

    config.MODELS_DIR = str(ROOT / "ProteinMPNN")
    config.ARTIFACTS_DIR = DATA
    config.MODELS_CACHE_DIR = None
    # one variant per deployment: MODEL_ID is the fully-qualified id; setup loads it.
    r = ProteinMPNNRouter(model_id="proteinmpnn_v_48_020", device=torch.device("cpu"))
    r.setup()
    return r


@pytest.fixture(scope="module")
def native_seq():
    from proteinmpnn_worker import native
    from proteinmpnn_worker.model import base

    complex_ = base.load_complex("6MRR.pdb", DATA)
    parsed, name = base.parsed_from_complex(complex_, ca_only=False)
    feat = base.build_features(
        parsed, name, torch.device("cpu"),
        ca_only=False, chains_to_design=None, fixed_positions=None,
    )
    return native.pmu._S_to_seq(feat.S[0], feat.chain_M[0])


def _route(router, envelope):
    rdata = router.preprocess(envelope)
    outs = list(router.compute(rdata))
    (output,) = router.postprocess(outs[0])
    return output


def test_registry_has_both_methods(router):
    assert set(router.registry) == {"score", "generate"}


def test_score_via_legacy_and_native_envelopes_agree(router, native_seq):
    from proteinmpnn_worker.results import score_key, score_params_id

    legacy = {
        "INPUT0": [
            json.dumps({
                "output_type": "score", "query_id": "Q1", "query_path": "6MRR.pdb",
                "sequences": [native_seq], "model_name": "v_48_020",
            })
        ]
    }
    native_env = {
        "type": "score", "query_id": "Q1", "query_path": "6MRR.pdb",
        "sequences": [native_seq], "model_id": "proteinmpnn_v_48_020",
    }

    out_legacy = _route(router, legacy)
    out_native = _route(router, native_env)

    import numpy as np

    assert out_legacy.name == "score" and len(out_legacy.data) == 1
    expected_key = score_key("proteinmpnn_v_48_020", score_params_id("Q1", 42), native_seq)
    assert out_legacy.key[0] == expected_key
    # legacy shim and native envelope route to the same variant → identical result
    assert np.array_equal(out_legacy.data, out_native.data)
    assert out_legacy.sequences == out_native.sequences
    assert out_legacy.key == out_native.key
