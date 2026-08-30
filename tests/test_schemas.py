"""Phase 4: Design A model-id registry + split score/generate input schemas."""

import pytest

from proteinmpnn_worker import schemas as s


@pytest.mark.parametrize(
    "model_id,expected",
    [
        ("proteinmpnn", ("v_48_020", False, False)),       # alias -> default vanilla
        ("solublempnn", ("v_48_020", False, True)),         # alias -> default soluble
        ("proteinmpnn_v_48_002", ("v_48_002", False, False)),
        ("proteinmpnn_v_48_030", ("v_48_030", False, False)),
        ("solublempnn_v_48_010", ("v_48_010", False, True)),
        ("proteinmpnn_ca_v_48_002", ("v_48_002", True, False)),
    ],
)
def test_parse_model_id(model_id, expected):
    assert s.parse_model_id(model_id) == expected


@pytest.mark.parametrize(
    "bad",
    [
        "foo_v_48_020",            # unknown family/prefix
        "proteinmpnn_v_48_999",    # version not offered
        "solublempnn_v_48_002",    # soluble only has 010/020
        "proteinmpnn_ca_v_48_030", # ca only has 002/010/020
    ],
)
def test_parse_model_id_rejects_invalid(bad):
    with pytest.raises(ValueError):
        s.parse_model_id(bad)


def test_build_model_id_roundtrips():
    for mid in ["proteinmpnn_v_48_020", "solublempnn_v_48_010", "proteinmpnn_ca_v_48_002"]:
        name, ca, sol = s.parse_model_id(mid)
        assert s.build_model_id(name, ca_only=ca, soluble=sol) == mid


def test_build_model_id_rejects_ca_and_soluble():
    with pytest.raises(ValueError, match="not a valid"):
        s.build_model_id("v_48_010", ca_only=True, soluble=True)


# ---- score schema ----------------------------------------------------------

@pytest.mark.parametrize(
    "arg,val",
    [
        ("temperature", 0.5), ("backbone_noise", 0.1), ("pssm", {"A": {}}),
        ("tie_positions", [[1, 2]]), ("omit_aas_global", ["C"]),
        ("aa_bias_global", {"A": 1.0}), ("pssm_multi", 0.5),
    ],
)
def test_score_inputs_rejects_generate_only_args(arg, val):
    with pytest.raises(ValueError, match="generate-only"):
        s.ProteinMPNNScoreInputs.from_kwargs(
            query_path="q.cif", query_id="Q1", sequences=["MKT"], **{arg: val}
        )


def test_score_inputs_drops_unknown_and_batch_args():
    # genuinely-unknown keys + batch controls (n_sequences/start_index) are dropped,
    # NOT rejected — only the generate-only sampling params fail.
    inp = s.ProteinMPNNScoreInputs.from_kwargs(
        query_path="q.cif", query_id="Q1", sequences=["MKT"],
        n_sequences=5, start_index=2, totally_unknown=1,
    )
    assert inp.query_id == "Q1" and inp.sequences == ["MKT"]
    assert not hasattr(inp, "temperature")


def test_score_inputs_requires_query_id_and_sequences():
    with pytest.raises(ValueError, match="query_id"):
        s.ProteinMPNNScoreInputs.from_kwargs(query_path="q.cif", sequences=["MKT"])
    with pytest.raises(ValueError, match="sequences"):
        s.ProteinMPNNScoreInputs.from_kwargs(query_path="q.cif", query_id="Q1")


def test_score_inputs_rejects_chains_fixed():
    with pytest.raises(ValueError, match="infers designable positions"):
        s.ProteinMPNNScoreInputs.from_kwargs(
            query_path="q.cif", query_id="Q1", sequences=["MKT"], chains_to_design=["A"]
        )


# ---- generate schema -------------------------------------------------------

def test_generate_inputs_keeps_sampling_args():
    inp = s.ProteinMPNNGenerateInputs.from_kwargs(
        query_path="q.cif", model_id="proteinmpnn_ca_v_48_002",
        n_sequences=8, temperature=0.2, omit_aas_global=["C"],
        tie_positions=[[1, 2]], pssm_multi=0.5, unknown=1,  # unknown dropped
    )
    assert inp.n_sequences == 8 and inp.temperature == 0.2
    assert inp.omit_aas_global == ["C"] and inp.tie_positions == [[1, 2]]
    assert inp.pssm_multi == 0.5


def test_generate_inputs_rejects_chains_fixed():
    with pytest.raises(ValueError, match="infers designable positions"):
        s.ProteinMPNNGenerateInputs.from_kwargs(query_path="q.cif", fixed_positions=[[1]])


@pytest.mark.parametrize("arg,val", [("backbone_noise", 0.1), ("probabilities_output_mode", "conditional")])
def test_generate_inputs_rejects_unsupported_args(arg, val):
    with pytest.raises(ValueError, match="not supported"):
        s.ProteinMPNNGenerateInputs.from_kwargs(query_path="q.cif", **{arg: val})


def test_generate_inputs_still_accepts_conditioning_args():
    # aa_bias*/pssm*/omit*/tie are kept (legacy-supported); only the two above are rejected.
    inp = s.ProteinMPNNGenerateInputs.from_kwargs(
        query_path="q.cif", aa_bias_global={"A": 1.0}, pssm={"A": {}},
        omit_aas_global=["C"], tie_positions=[[1, 2]],
    )
    assert inp.aa_bias_global == {"A": 1.0} and inp.pssm == {"A": {}}
