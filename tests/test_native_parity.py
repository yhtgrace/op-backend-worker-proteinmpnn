"""Phase 1 regression + determinism tests for in-process ProteinMPNN inference.

native.py calls the VERBATIM vendored model, so correctness reduces to:
(1) determinism — identical output across runs for a fixed seed, and
(2) regression — output matches the committed golden (tests/data/6MRR_golden.json).

The golden was produced on CPU (see gen via scripts/gen_golden, seed 37); these
tests force CPU so they're backend-portable. They are skipped when torch or the
v_48_020 checkpoint aren't available (e.g. before the ProteinMPNN clone / weights
are present), so the suite stays green in lightweight environments.

NOTE: this is NOT a byte-for-byte match against the upstream run-script — score
depends on a random decode order, and the run-script seeds the global RNG before
model construction (a stream a long-lived worker can't reproduce). Native pins the
decode order via a dedicated Generator(seed) instead. See native.score_sequences.
"""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = ROOT / "tests" / "data" / "6MRR_golden.json"
PDB_PATH = ROOT / "tests" / "data" / "6MRR.pdb"
CKPT = ROOT / "ProteinMPNN" / "vanilla_model_weights" / "v_48_020.pt"

pytestmark = pytest.mark.skipif(
    not CKPT.exists(),
    reason="v_48_020 checkpoint not present (run the pixi clone task to fetch ProteinMPNN weights)",
)


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN_PATH.read_text())


@pytest.fixture(scope="module")
def model_and_feat():
    from proteinmpnn_worker import native

    device = torch.device("cpu")
    model = native.load_model(str(CKPT), ca_only=False, device=device)
    pdb = native.parse_pdb(str(PDB_PATH), ca_only=False)
    name = pdb[0]["name"]
    all_chains = [k[-1] for k in pdb[0] if k.startswith("seq_chain")]
    feat = native.featurize(pdb, device, chain_id_dict={name: (all_chains, [])})
    return native, model, feat, device


def _run(native, model, feat, device, seed):
    seq = native.pmu._S_to_seq(feat.S[0], feat.chain_M[0])
    score = native.score_sequences(model, feat, [seq], device=device, seed=seed)[0]
    gen = native.generate(
        model, feat, num_sequences=2, temperature=0.1, device=device, seed=seed,
        omit_AAs_np=native.omit_aas_array("X"), bias_AAs_np=np.zeros(len(native.ALPHABET)),
    )
    return seq, score, gen


def test_score_matches_golden(model_and_feat, golden):
    native, model, feat, device = model_and_feat
    seq, score, _ = _run(native, model, feat, device, golden["seed"])
    assert seq == golden["native_sequence"]
    assert score == pytest.approx(golden["score_candidate_native_seq"], abs=1e-3)


def test_generate_matches_golden(model_and_feat, golden):
    native, model, feat, device = model_and_feat
    _, _, gen = _run(native, model, feat, device, golden["seed"])
    assert len(gen) == len(golden["generate"])
    for got, exp in zip(gen, golden["generate"]):
        assert got.seq == exp["seq"]
        assert got.score == pytest.approx(exp["score"], abs=1e-3)
        assert got.seq_recovery == pytest.approx(exp["seq_recovery"], abs=1e-3)


def test_inference_is_deterministic(model_and_feat, golden):
    """Same seed → identical score + sampled sequences across independent runs."""
    native, model, feat, device = model_and_feat
    seq1, score1, gen1 = _run(native, model, feat, device, golden["seed"])
    seq2, score2, gen2 = _run(native, model, feat, device, golden["seed"])
    assert seq1 == seq2
    assert score1 == pytest.approx(score2, abs=1e-9)
    assert [g.seq for g in gen1] == [g.seq for g in gen2]
    assert [g.score for g in gen1] == pytest.approx([g.score for g in gen2], abs=1e-9)
