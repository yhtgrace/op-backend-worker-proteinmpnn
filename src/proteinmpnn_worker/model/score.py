"""``score`` inference method: per-variant log-likelihood of candidate sequences.

Replaces the legacy ``score`` branch of ``handler.compute`` (which shelled out to
``protein_mpnn_run.py --score_only``). Forces seed=42 / one decode sample so the
content-addressed result is reproducible (#337); the cache key is
``params_id = hash{query_id, seed}`` and the storage key is
``sequences/{model_id}/{params_id}/{md5(seq)[:6]}/{md5(seq)[6:]}/score`` with payload
``"{sequence},{score}"`` (byte-identical to the legacy blob the Go reader expects).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator

import numpy as np
from protwork.inference import InferenceMethod
from protwork.inference.foundational.method import ScoreOutput
from protwork.outputs import Output

from .. import native
from ..results import score_key, score_params_id
from ..schemas import ProteinMPNNScoreInputs
from . import base
from .base import StructureData


@dataclasses.dataclass
class ScoreState:
    """Per-request scalars threaded through compute/postprocess.

    The model + ``model_id`` are per-deployment (held on the method); only
    request-specific data lives here.
    """

    params_id: str
    sequences: list[str]


class ScoreMethod(base.MethodBase, InferenceMethod[ProteinMPNNScoreInputs, StructureData, ScoreState, list]):
    input_schema = ProteinMPNNScoreInputs

    def preprocess(self, inputs: ProteinMPNNScoreInputs) -> tuple[StructureData, ScoreState]:
        complex_ = base.load_complex(inputs.query_path, self.artifacts_dir)
        base.validate_backbone(complex_, self.ca_only)
        parsed, name = base.parsed_from_complex(complex_, self.ca_only)
        # Design A: chains/fixed inferred from X (score can also score a full structure).
        chains, fixed = base.autodetect_designable(complex_, require_designable=False)
        feat = base.build_features(
            parsed, name, self.device,
            ca_only=self.ca_only, chains_to_design=chains, fixed_positions=fixed,
        )
        assert inputs.query_id is not None and inputs.sequences is not None  # enforced by schema
        state = ScoreState(
            params_id=score_params_id(inputs.query_id, base.SCORE_SEED),
            sequences=list(inputs.sequences),
        )
        return StructureData([feat]), state

    def compute(
        self, data: StructureData, state: ScoreState
    ) -> Iterator[tuple[StructureData, ScoreState, list]]:
        scores = native.score_sequences(
            self.model, data.feats[0], state.sequences,
            device=self.device, seed=base.SCORE_SEED,
        )
        yield data, state, scores

    def postprocess(
        self, data: StructureData, state: ScoreState, results: list
    ) -> tuple[Output | None, ...]:
        keys = [score_key(self.model_id, state.params_id, seq) for seq in state.sequences]
        return (
            ScoreOutput(
                name="score",
                data=np.asarray(results, dtype=np.float32),
                sequences=list(state.sequences),
                key=keys,
            ),
        )
