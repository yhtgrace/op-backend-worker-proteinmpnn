"""Phase 3: ProteinMPNN weight loading + per-variant cache.

variant_relpath is a pure mapping (always tested). WeightStore loading is exercised
against the local ProteinMPNN clone weights when present (skipped otherwise).
"""

from pathlib import Path

import pytest

from proteinmpnn_worker import weights

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_ROOT = ROOT / "ProteinMPNN"


def test_variant_relpath():
    assert weights.variant_relpath("v_48_020") == "vanilla_model_weights/v_48_020.pt"
    assert weights.variant_relpath("v_48_010", soluble=True) == "soluble_model_weights/v_48_010.pt"
    assert weights.variant_relpath("v_48_002", ca_only=True) == "ca_model_weights/v_48_002.pt"


def test_variant_relpath_rejects_ca_and_soluble():
    with pytest.raises(ValueError, match="not a valid"):
        weights.variant_relpath("v_48_010", ca_only=True, soluble=True)


@pytest.mark.skipif(
    not (WEIGHTS_ROOT / "vanilla_model_weights" / "v_48_020.pt").exists(),
    reason="ProteinMPNN weights not present (run the pixi clone task)",
)
class TestWeightStore:
    @pytest.fixture(scope="class")
    def store(self):
        import torch

        return weights.WeightStore(str(WEIGHTS_ROOT), device=torch.device("cpu"))

    def test_loads_vanilla_variant(self, store):
        from proteinmpnn_worker.vendor.proteinmpnn import protein_mpnn_utils as pmu

        model = store.get("v_48_020")
        assert isinstance(model, pmu.ProteinMPNN)

    def test_caches_per_variant(self, store):
        assert store.get("v_48_020") is store.get("v_48_020")
        # different variant → different cached object
        assert store.get("v_48_020") is not store.get("v_48_010", soluble=True)

    def test_loads_each_family(self, store):
        from proteinmpnn_worker.vendor.proteinmpnn import protein_mpnn_utils as pmu

        assert isinstance(store.get("v_48_010", soluble=True), pmu.ProteinMPNN)
        assert isinstance(store.get("v_48_002", ca_only=True), pmu.ProteinMPNN)
