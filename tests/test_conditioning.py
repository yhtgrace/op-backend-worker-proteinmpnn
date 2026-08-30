"""Phase 2: conditioning-dict builders + indexing record extractors.

Two layers:
1. Unit tests pinning each builder's output shape.
2. A golden cross-check that runs the ORIGINAL helper scripts as subprocesses and
   asserts the inlined builders produce byte-identical dicts — the real proof that
   removing the subprocess didn't change behavior. Skipped if the ProteinMPNN
   clone (helper_scripts/) isn't present.

These are torch-free (the helper scripts only read seq_chain_*/name), so they run
fast and don't need weights.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from proteinmpnn_worker import conditioning
from proteinmpnn_worker.indexing import (
    chain_lengths_from_record,
    chain_sequences_from_record,
)

ROOT = Path(__file__).resolve().parent.parent
HELPERS = ROOT / "ProteinMPNN" / "helper_scripts"

# A synthetic parsed record (the shape native.parse_pdb / parse_multiple_chains emit).
RECORD = {"name": "TEST", "seq_chain_A": "ACDEFG", "seq_chain_B": "HIKLM"}
ALL_CHAINS = ["A", "B"]


# ---- indexing record extractors -------------------------------------------

def test_chain_extractors_from_record():
    assert chain_sequences_from_record(RECORD) == {"A": "ACDEFG", "B": "HIKLM"}
    assert chain_lengths_from_record(RECORD) == {"A": 6, "B": 5}


# ---- builder unit tests ----------------------------------------------------

def test_chain_id_dict():
    assert conditioning.chain_id_dict("TEST", ALL_CHAINS, ["A"]) == {"TEST": (["A"], ["B"])}


def test_fixed_positions_dict():
    out = conditioning.fixed_positions_dict("TEST", ALL_CHAINS, ["A"], [[1, 3]])
    assert out == {"TEST": {"A": [1, 3], "B": []}}


def test_fixed_positions_dict_length_mismatch():
    with pytest.raises(ValueError, match="must match"):
        conditioning.fixed_positions_dict("TEST", ALL_CHAINS, ["A", "B"], [[1]])


def test_tied_positions_dict():
    out = conditioning.tied_positions_dict("TEST", ["A", "B"], [[1, 2], [1, 2]])
    assert out == {"TEST": [{"A": [1], "B": [1]}, {"A": [2], "B": [2]}]}


def test_omit_bias_pssm_dicts_are_name_keyed():
    assert conditioning.omit_aa_dict("TEST", {"A": [([1, 2], "GP")]}) == {
        "TEST": {"A": [([1, 2], "GP")]}
    }
    assert conditioning.bias_by_res_dict("TEST", {"A": [[0.1] * 21]}) == {"TEST": {"A": [[0.1] * 21]}}
    assert conditioning.pssm_dict("TEST", {"A": {"pssm_coef": [0.5]}}) == {
        "TEST": {"A": {"pssm_coef": [0.5]}}
    }


def test_bias_aas_np():
    arr = conditioning.bias_aas_np({"A": -1.1, "F": 0.7})
    expected = np.zeros(21)
    expected[0] = -1.1  # A
    expected[4] = 0.7   # F (ACDEF -> index 4)
    np.testing.assert_allclose(arr, expected)
    np.testing.assert_allclose(conditioning.bias_aas_np(None), np.zeros(21))


# ---- golden cross-check vs the original helper scripts ----------------------

pytestmark_helpers = pytest.mark.skipif(
    not HELPERS.exists(), reason="ProteinMPNN/helper_scripts not present (run the pixi clone task)"
)


def _run_helper(script: str, args: list[str], tmp_path: Path, record: dict) -> dict:
    inp = tmp_path / "parsed.jsonl"
    out = tmp_path / "out.jsonl"
    inp.write_text(json.dumps(record) + "\n")
    subprocess.run(
        [sys.executable, str(HELPERS / script), "--input_path", str(inp),
         "--output_path", str(out), *args],
        check=True,
    )
    return json.loads(out.read_text())


@pytestmark_helpers
def test_chain_id_dict_matches_helper(tmp_path):
    ref = _run_helper("assign_fixed_chains.py", ["--chain_list", "A"], tmp_path, RECORD)
    ours = conditioning.chain_id_dict("TEST", ALL_CHAINS, ["A"])
    # helper writes JSON (tuples -> lists); compare structurally
    assert ref == {"TEST": [["A"], ["B"]]}
    assert {k: [list(v[0]), list(v[1])] for k, v in ours.items()} == ref


@pytestmark_helpers
def test_fixed_positions_dict_matches_helper(tmp_path):
    ref = _run_helper(
        "make_fixed_positions_dict.py", ["--chain_list", "A", "--position_list", "1 3"],
        tmp_path, RECORD,
    )
    ours = conditioning.fixed_positions_dict("TEST", ALL_CHAINS, ["A"], [[1, 3]])
    assert ours == ref


@pytestmark_helpers
def test_tied_positions_dict_matches_helper(tmp_path):
    ref = _run_helper(
        "make_tied_positions_dict.py", ["--chain_list", "A B", "--position_list", "1 2, 1 2"],
        tmp_path, RECORD,
    )
    ours = conditioning.tied_positions_dict("TEST", ["A", "B"], [[1, 2], [1, 2]])
    assert ours == ref
