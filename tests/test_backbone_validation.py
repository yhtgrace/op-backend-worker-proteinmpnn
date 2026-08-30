"""Phase 5/6: validate_backbone — reject input/model atom-content mismatches.

Unit-tested with fake complexes (controlled NaN coords) so no weights/structure files
are needed. Atom slots: 0=N, 1=CA, 2=C, 3=CB, 4=O.
"""

import logging
import types

import numpy as np
import pytest

from proteinmpnn_worker.model import base


def _complex(coords_by_chain):
    return types.SimpleNamespace(
        proteins={
            cid: types.SimpleNamespace(coordinates=c) for cid, c in coords_by_chain.items()
        }
    )


def _full_backbone(length=4):
    return np.zeros((length, 5, 3), dtype=np.float32)  # all atoms finite


def _ca_only(length=4):
    c = np.full((length, 5, 3), np.nan, dtype=np.float32)
    c[:, 1] = 0.0  # only CA finite
    return c


def test_full_model_accepts_full_backbone():
    base.validate_backbone(_complex({"A": _full_backbone()}), ca_only=False)  # no raise


def test_full_model_rejects_ca_only_structure():
    with pytest.raises(ValueError, match="CA-only coordinates"):
        base.validate_backbone(_complex({"A": _ca_only()}), ca_only=False)


def test_ca_only_model_accepts_ca_only_structure():
    base.validate_backbone(_complex({"A": _ca_only()}), ca_only=True)  # no raise


def test_ca_only_model_warns_on_full_backbone(caplog):
    with caplog.at_level(logging.WARNING):
        base.validate_backbone(_complex({"A": _full_backbone()}), ca_only=True)  # no raise
    assert any("ignoring non-CA atoms" in r.message for r in caplog.records)


def test_rejects_missing_ca():
    no_ca = np.full((4, 5, 3), np.nan, dtype=np.float32)  # no CA either
    with pytest.raises(ValueError, match="no CA"):
        base.validate_backbone(_complex({"A": no_ca}), ca_only=False)
