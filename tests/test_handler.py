"""Tests for ProteinMPNNHandler defaults parsing."""

from types import SimpleNamespace

import numpy as np
import pytest

from proteinmpnn_worker.handler import ProteinMPNNHandler
from proteinmpnn_worker.schemas import ProteinMPNNArgs


def _make_protein(sequence: str) -> SimpleNamespace:
    coords = np.zeros((len(sequence), 5, 3))
    return SimpleNamespace(sequence=sequence.encode(), coordinates=coords)


def _make_model(chains: dict[str, str]) -> SimpleNamespace:
    return SimpleNamespace(
        proteins={cid: _make_protein(seq) for cid, seq in chains.items()}
    )


def _make_args(**overrides) -> ProteinMPNNArgs:
    defaults = dict(id="batch", job_id="job", query_path="ignored.cif")
    defaults.update(overrides)
    return ProteinMPNNArgs.from_kwargs(**defaults)


@pytest.fixture(scope="module")
def handler() -> ProteinMPNNHandler:
    return ProteinMPNNHandler()


def test_parse_defaults_auto_detects_chains_and_fixed_positions_from_x(handler):
    model = _make_model({"A": "MAXKXR", "B": "GHIJK"})
    args = _make_args()

    handler._parse_query_model_defaults(model, args)

    assert args.chains_to_design == ["A"]
    assert args.fixed_positions == [[1, 2, 4, 6]]


def test_parse_defaults_rejects_generate_with_no_x_and_no_explicit_chains(handler):
    model = _make_model({"A": "MAGKR", "B": "GHIJK"})
    args = _make_args()

    with pytest.raises(ValueError, match="No designable positions"):
        handler._parse_query_model_defaults(model, args)


def test_parse_defaults_accepts_explicit_chains_to_design_without_x(handler):
    model = _make_model({"A": "MAGKR", "B": "GHIJK"})
    args = _make_args(chains_to_design=["A"])

    handler._parse_query_model_defaults(model, args)

    assert args.chains_to_design == ["A"]
    assert args.fixed_positions is None


def test_parse_defaults_allows_score_mode_without_x_or_chains(handler):
    model = _make_model({"A": "MAGKR"})
    args = _make_args(output_type="score", sequences=["MAGKR"])

    handler._parse_query_model_defaults(model, args)

    assert args.chains_to_design is None
    assert args.fixed_positions is None


def test_parse_defaults_preserves_user_provided_args(handler):
    model = _make_model({"A": "MAXKR"})
    args = _make_args(chains_to_design=["A"], fixed_positions=[[1]])

    handler._parse_query_model_defaults(model, args)

    assert args.chains_to_design == ["A"]
    assert args.fixed_positions == [[1]]
