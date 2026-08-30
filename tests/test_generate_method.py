"""Phase 6: GenerateMethod + multichain assembly.

Covers: the Design A "requires X" contract, the pure assemble helper (incl. terminal
restore), native sampling via build_features, and the full method compute/postprocess
(storage key + payload + determinism). Skipped without weights.
"""

import types
from pathlib import Path

import pytest

from proteinmpnn_worker.model.generate import assemble_full_sequence

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parent.parent
DATA = str(ROOT / "tests" / "data")
CKPT = ROOT / "ProteinMPNN" / "vanilla_model_weights" / "v_48_020.pt"
MODEL_ID = "proteinmpnn_v_48_020"


# ---- pure assembly helper (no model needed) --------------------------------

def _prot(seq: str):
    return types.SimpleNamespace(sequence=seq.encode())


def test_assemble_designed_plus_fixed_chain():
    proteins = {"A": _prot("MKTAYIAKQR"), "B": _prot("GGGG")}
    parsed = {"A": "MKTAYIAKQR", "B": "GGGG"}
    # A designed (same length), B kept original; joined sorted A:B
    full = assemble_full_sequence(proteins, parsed, ["A"], ["WWWWWWWWWW"])
    assert full == "WWWWWWWWWW:GGGG"


def test_assemble_restores_trimmed_termini():
    # parse trimmed MN..K -> ABCDE; designed QQQQQ restored back into MN..K
    proteins = {"A": _prot("MNABCDEK")}
    parsed = {"A": "ABCDE"}
    assert assemble_full_sequence(proteins, parsed, ["A"], ["QQQQQ"]) == "MNQQQQQK"


# ---- model-backed tests ----------------------------------------------------

pytestmark = pytest.mark.skipif(not CKPT.exists(), reason="ProteinMPNN weights not present")


@pytest.fixture(scope="module")
def ws():
    from proteinmpnn_worker import weights

    return weights.WeightStore(str(ROOT / "ProteinMPNN"), device=torch.device("cpu"))


@pytest.fixture(scope="module")
def designable_feat(ws):
    """6MRR has no X; force chains_to_design=['A'] to get a designable monomer feat."""
    from proteinmpnn_worker.model import base

    complex_ = base.load_complex("6MRR.pdb", DATA)
    parsed, name = base.parsed_from_complex(complex_, ca_only=False)
    feat = base.build_features(
        parsed, name, torch.device("cpu"),
        ca_only=False, chains_to_design=["A"], fixed_positions=None,
    )
    return complex_, parsed, feat


def test_preprocess_requires_designable_positions(ws):
    from proteinmpnn_worker.model.generate import GenerateMethod
    from proteinmpnn_worker.schemas import ProteinMPNNGenerateInputs

    method = GenerateMethod(
        model=ws.get("v_48_020"), model_id=MODEL_ID,
        device=torch.device("cpu"), artifacts_dir=DATA,
    )
    inputs = ProteinMPNNGenerateInputs.from_kwargs(
        query_path="6MRR.pdb", model_id=MODEL_ID, n_sequences=1
    )
    with pytest.raises(ValueError, match="No designable positions"):
        method.preprocess(inputs)  # 6MRR has no X-masked residues


def test_native_generate_shape_and_determinism(ws, designable_feat):
    from proteinmpnn_worker import conditioning, native

    _, _, feat = designable_feat
    kw = dict(
        num_sequences=2, temperature=0.1, device=torch.device("cpu"), seed=37,
        omit_AAs_np=native.omit_aas_array("X"), bias_AAs_np=conditioning.bias_aas_np(None),
    )
    model = ws.get("v_48_020")
    samples = native.generate(model, feat, **kw)
    assert len(samples) == 2
    assert all(s.designed_chain_ids == ["A"] for s in samples)
    assert all("/" not in s.seq for s in samples)  # monomer → single chain
    again = native.generate(model, feat, **kw)
    assert [s.seq for s in samples] == [s.seq for s in again]  # deterministic for fixed seed


def test_generate_method_output_contract(ws, designable_feat):
    from proteinmpnn_worker import conditioning, native
    from proteinmpnn_worker.model.base import StructureData
    from proteinmpnn_worker.model.generate import GenerateMethod, GenerateState
    from proteinmpnn_worker.results import generate_key

    complex_, parsed, feat = designable_feat
    method = GenerateMethod(
        model=ws.get("v_48_020"), model_id=MODEL_ID,
        device=torch.device("cpu"), artifacts_dir=DATA,
    )
    state = GenerateState(
        job_id="job-1", start_index=0,
        complex_=complex_, parsed=parsed, n_sequences=2, temperature=0.1, seed=37,
        omit_AAs_np=native.omit_aas_array("X"), bias_AAs_np=conditioning.bias_aas_np(None),
    )
    data = StructureData([feat])
    _, _, samples = next(method.compute(data, state))
    (out,) = method.postprocess(data, state, samples)

    assert out.name == "generate"  # ScoreOutput(name="generate")
    assert len(out.data) == 2 and len(out.key) == 2 and len(out.sequences) == 2
    assert out.key == [generate_key(MODEL_ID, "job-1", 0), generate_key(MODEL_ID, "job-1", 1)]
    orig_len = len(complex_.proteins["A"].sequence.decode())
    for seq in out.sequences:
        assert ":" not in seq and len(seq) == orig_len  # monomer, restored to original length
    # each offload item encodes to "{sequence},{score}"
    for _k, item in out.items():
        seq_part, score_part = item.encode().decode().rsplit(",", 1)
        assert ":" not in seq_part
        float(score_part)

    # determinism: same seed → identical samples
    _, _, samples2 = next(method.compute(data, state))
    (out2,) = method.postprocess(data, state, samples2)
    assert out.sequences == out2.sequences
    import numpy as np

    assert np.array_equal(out.data, out2.data)
