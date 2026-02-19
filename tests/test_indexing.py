import json

import pytest

from proteinmpnn_worker.indexing import (
    load_parsed_chain_lengths,
    normalize_design_positions,
    normalize_omit_aas_per_chain_position,
    validate_aa_bias_per_position,
)


def test_load_parsed_chain_lengths_reads_seq_chain_lengths(tmp_path):
    parsed_path = tmp_path / "parsed_pdbs.jsonl"
    parsed_path.write_text(
        json.dumps({"name": "job", "seq_chain_A": "ABCDE", "seq_chain_B": "XYZ"})
        + "\n"
    )

    chain_lengths = load_parsed_chain_lengths(parsed_path)

    assert chain_lengths == {"A": 5, "B": 3}


def test_normalize_design_positions_accepts_valid_one_based_positions():
    normalized, dropped, zero_based = normalize_design_positions(
        field_name="fixed_positions",
        chains_to_design=["A"],
        per_chain_positions=[[1, 3, 5]],
        chain_lengths={"A": 5},
    )

    assert normalized == [[1, 3, 5]]
    assert dropped == {}
    assert zero_based == []


def test_normalize_design_positions_rejects_out_of_range_positions():
    with pytest.raises(ValueError, match="chain=A, chain_length=5"):
        normalize_design_positions(
            field_name="fixed_positions",
            chains_to_design=["A"],
            per_chain_positions=[[1, 6]],
            chain_lengths={"A": 5},
            auto_filter_out_of_range=False,
        )


def test_normalize_design_positions_converts_zero_based_positions():
    normalized, dropped, zero_based = normalize_design_positions(
        field_name="tie_positions",
        chains_to_design=["A"],
        per_chain_positions=[[0, 1, 4]],
        chain_lengths={"A": 5},
    )

    assert normalized == [[1, 2, 5]]
    assert dropped == {}
    assert zero_based == ["A"]


def test_normalize_design_positions_auto_filters_drifted_auto_positions():
    normalized, dropped, zero_based = normalize_design_positions(
        field_name="fixed_positions",
        chains_to_design=["A"],
        per_chain_positions=[[1, 6, 2]],
        chain_lengths={"A": 5},
        auto_filter_out_of_range=True,
    )

    assert normalized == [[1, 2]]
    assert dropped == {"A": [6]}
    assert zero_based == []


def test_normalize_omit_aas_per_chain_position_validates_and_converts_zero_based():
    normalized, zero_based = normalize_omit_aas_per_chain_position(
        omit_aas_per_chain_position={"A": [([0, 1], "GP")]},
        chain_lengths={"A": 5},
    )

    assert normalized == {"A": [([1, 2], "GP")]}
    assert zero_based == ["A"]


def test_validate_aa_bias_per_position_rejects_rows_exceeding_chain_length():
    with pytest.raises(ValueError, match="chain=A, chain_length=2, received_rows=3"):
        validate_aa_bias_per_position(
            aa_bias_per_position={
                "A": [[0.1] * 21, [0.2] * 21, [0.3] * 21],
            },
            chain_lengths={"A": 2},
        )
