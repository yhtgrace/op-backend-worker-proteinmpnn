"""Native-inference parity across the upstream ProteinMPNN example matrix.

The 6MRR-monomer path is covered by test_native_parity; this exercises the
*conditioning* modes the upstream examples use — multichain, fixed positions, tied
positions, homooligomer, AA bias — directly through the native layer
(`base.build_features` + `native.generate`), which is where the in-process
conditioning (chain masks, fixed/tied dicts) is at risk.

native is NOT bit-exact vs the run-script (decode-order RNG seeded before model
construction upstream — see native.py), so we assert **correctness properties +
determinism**, not exact-value parity. Structures come from the ProteinMPNN clone
(`inputs/`); skipped without it/weights. Uses explicit chains/fixed/tied at the
native layer (the method-level Design A autodetect/reject is tested separately).
"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "ProteinMPNN" / "vanilla_model_weights" / "v_48_020.pt"
INPUTS = ROOT / "ProteinMPNN" / "inputs"
SEED = 37

pytestmark = [
    pytest.mark.skipif(not CKPT.exists(), reason="ProteinMPNN clone/weights not present"),
    pytest.mark.slow,
]


@pytest.fixture(scope="module")
def model():
    from proteinmpnn_worker import weights

    return weights.WeightStore(str(ROOT / "ProteinMPNN"), device=torch.device("cpu")).get("v_48_020")


def _feat(pdb_relpath, *, chains_to_design=None, fixed_positions=None, tie_positions=None):
    from proteinmpnn_worker import native
    from proteinmpnn_worker.model import base

    parsed = native.parse_pdb(str(INPUTS / pdb_relpath))
    feat = base.build_features(
        parsed, parsed[0]["name"], torch.device("cpu"), ca_only=False,
        chains_to_design=chains_to_design, fixed_positions=fixed_positions, tie_positions=tie_positions,
    )
    return parsed, feat


def _gen(model, feat, *, n=1, bias_aas=None):
    from proteinmpnn_worker import conditioning, native

    return native.generate(
        model, feat, num_sequences=n, temperature=0.1, device=torch.device("cpu"), seed=SEED,
        omit_AAs_np=native.omit_aas_array("X"),
        bias_AAs_np=bias_aas if bias_aas is not None else conditioning.bias_aas_np(None),
    )


def test_multichain_generate_reassembly_and_determinism(model):
    # 3HTN: A/B/C each 143. Design A+B (C fixed) → "designedA/designedB".
    _, feat = _feat("PDB_complexes/pdbs/3HTN.pdb", chains_to_design=["A", "B"], fixed_positions=None)
    samples = _gen(model, feat, n=2)
    for s in samples:
        segs = s.seq.split("/")
        assert len(segs) == 2                       # two designed chains, '/'-joined
        assert [len(x) for x in segs] == [143, 143]
        assert s.designed_chain_ids == ["A", "B"]
    again = _gen(model, feat, n=2)
    assert [s.seq for s in samples] == [s.seq for s in again]   # deterministic


def test_fixed_positions_are_retained(model):
    from proteinmpnn_worker import indexing

    parsed, feat = _feat("PDB_complexes/pdbs/3HTN.pdb", chains_to_design=["A"], fixed_positions=[[1, 2, 3, 4, 5]])
    orig_a = indexing.chain_sequences_from_record(parsed[0])["A"]
    (s,) = _gen(model, feat, n=1)
    assert "/" not in s.seq                          # single designed chain
    assert s.seq[:5] == orig_a[:5]                   # fixed positions 1-5 kept native
    assert s.seq[5:] != orig_a[5:]                   # the rest is redesigned


def test_tied_positions_are_identical_across_chains(model):
    # tie positions 1-3 of A with 1-3 of B → those residues must match across chains.
    _, feat = _feat("PDB_complexes/pdbs/3HTN.pdb", chains_to_design=["A", "B"], tie_positions=[[1, 2, 3], [1, 2, 3]])
    (s,) = _gen(model, feat, n=1)
    seg_a, seg_b = s.seq.split("/")
    assert seg_a[:3] == seg_b[:3]


def test_homooligomer_chains_are_identical(model):
    # 4GYT: A/B both 177. Tie ALL positions → the two designed chains must be identical.
    length = 177
    all_pos = list(range(1, length + 1))
    _, feat = _feat("PDB_homooligomers/pdbs/4GYT.pdb", chains_to_design=["A", "B"], tie_positions=[all_pos, all_pos])
    (s,) = _gen(model, feat, n=1)
    seg_a, seg_b = s.seq.split("/")
    assert seg_a == seg_b


def test_score_strips_chain_delimiters(model):
    # A ':'-delimited candidate (the multichain API form) must score identically to the
    # concatenated form — the delimiter is stripped for the model input (regression:
    # native.encode_sequence would KeyError on ':'). Fast: 6MRR monomer.
    from proteinmpnn_worker import native

    _, feat = _feat("PDB_monomers/pdbs/6MRR.pdb", chains_to_design=None)
    full = native.pmu._S_to_seq(feat.S[0], torch.ones_like(feat.chain_M[0]))  # all residues, S order
    delimited = full[:30] + ":" + full[30:]  # insert a chain delimiter (stripped before encoding)
    cpu = torch.device("cpu")
    s_full = native.score_sequences(model, feat, [full], device=cpu, seed=42)
    s_delim = native.score_sequences(model, feat, [delimited], device=cpu, seed=42)
    assert s_delim[0] == pytest.approx(s_full[0], abs=1e-9)


def test_score_rejects_length_mismatch(model):
    from proteinmpnn_worker import native

    _, feat = _feat("PDB_monomers/pdbs/6MRR.pdb", chains_to_design=None)
    with pytest.raises(ValueError, match="does not match the structure"):
        native.score_sequences(model, feat, ["ACDEFG"], device=torch.device("cpu"), seed=42)


def test_multichain_score_end_to_end(model):
    # 3HTN A/B/C (143 each): score the structure's own ':'-delimited sequence.
    from proteinmpnn_worker import native

    _, feat = _feat("PDB_complexes/pdbs/3HTN.pdb", chains_to_design=None)
    full = native.pmu._S_to_seq(feat.S[0], torch.ones_like(feat.chain_M[0]))  # 429 residues
    delimited = ":".join([full[0:143], full[143:286], full[286:429]])  # per-chain, ':'-joined
    cpu = torch.device("cpu")
    (score,) = native.score_sequences(model, feat, [delimited], device=cpu, seed=42)
    assert score == pytest.approx(
        native.score_sequences(model, feat, [delimited], device=cpu, seed=42)[0], abs=1e-9
    )  # deterministic
    import math

    assert math.isfinite(score)


def test_aa_bias_enriches_target_residue(model):
    from proteinmpnn_worker import conditioning

    _, feat = _feat("PDB_complexes/pdbs/3HTN.pdb", chains_to_design=["A"])
    biased = conditioning.bias_aas_np({"A": 100.0})  # extreme bias toward alanine
    (s,) = _gen(model, feat, n=1, bias_aas=biased)
    assert s.seq.count("A") / len(s.seq) > 0.8       # output dominated by the biased AA
