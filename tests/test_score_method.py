"""Phase 5: end-to-end ScoreMethod (preprocess -> compute -> postprocess).

Validates the protwork InferenceMethod wiring + the storage-key/payload contract +
determinism. Numerical correctness of the underlying score is covered by
test_native_parity (native is what this method calls). Skipped without weights.
"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parent.parent
DATA = str(ROOT / "tests" / "data")
CKPT = ROOT / "ProteinMPNN" / "vanilla_model_weights" / "v_48_020.pt"

pytestmark = pytest.mark.skipif(not CKPT.exists(), reason="ProteinMPNN weights not present")

MODEL_ID = "proteinmpnn_v_48_020"
QUERY_ID = "Q1"


@pytest.fixture(scope="module")
def method():
    from proteinmpnn_worker import weights
    from proteinmpnn_worker.model.score import ScoreMethod

    ws = weights.WeightStore(str(ROOT / "ProteinMPNN"), device=torch.device("cpu"))
    return ScoreMethod(
        model=ws.get("v_48_020"), model_id=MODEL_ID,
        device=torch.device("cpu"), artifacts_dir=DATA,
    )


@pytest.fixture(scope="module")
def native_seq():
    # Derive the structure's own sequence (correct length/order) via the same
    # preprocessing the method uses, so it's a valid scoring candidate.
    from proteinmpnn_worker import native
    from proteinmpnn_worker.model import base

    complex_ = base.load_complex("6MRR.pdb", DATA)
    parsed, name = base.parsed_from_complex(complex_, ca_only=False)
    chains, fixed = base.autodetect_designable(complex_, require_designable=False)
    feat = base.build_features(
        parsed, name, torch.device("cpu"),
        ca_only=False, chains_to_design=chains, fixed_positions=fixed,
    )
    return native.pmu._S_to_seq(feat.S[0], feat.chain_M[0])


def _run(method, seq):
    from proteinmpnn_worker.schemas import ProteinMPNNScoreInputs

    inputs = ProteinMPNNScoreInputs.from_kwargs(
        query_path="6MRR.pdb", query_id=QUERY_ID, sequences=[seq], model_id=MODEL_ID,
    )
    data, state = method.preprocess(inputs)
    data2, state2, value = next(method.compute(data, state))
    (output,) = method.postprocess(data2, state2, value)
    return output, value


def test_score_output_contract(method, native_seq):
    from proteinmpnn_worker.results import score_key, score_params_id
    from proteinmpnn_worker.model import base

    output, value = _run(method, native_seq)
    assert output.name == "score"  # ScoreOutput
    assert len(output.data) == 1 and len(output.key) == 1
    assert output.sequences == [native_seq]
    assert float(output.data[0]) == pytest.approx(value[0], abs=1e-6)
    # storage key contract
    pid = score_params_id(QUERY_ID, base.SCORE_SEED)
    assert output.key[0] == score_key(MODEL_ID, pid, native_seq)
    # items() yields one (key, item) for offload, encoding to "{sequence},{score}"
    (k, item), = list(output.items())
    assert k == output.key[0]
    seq_part, score_part = item.encode().decode().split(",", 1)
    assert seq_part == native_seq
    assert float(score_part) == pytest.approx(value[0], abs=1e-6)


def test_score_is_deterministic(method, native_seq):
    _, v1 = _run(method, native_seq)
    _, v2 = _run(method, native_seq)
    assert v1[0] == pytest.approx(v2[0], abs=1e-9)
