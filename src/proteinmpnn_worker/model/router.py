"""The ProteinMPNN router: dispatches ``score``/``generate`` on one worker.

A single worker serves all variants — the per-request ``model_id`` selects the
weight variant (loaded + cached by :class:`WeightStore`), matching the legacy
worker (which took model_name/ca_only/soluble per request). ``setup`` builds the
weight store on the resolved device and registers the two inference methods.

``preprocess`` adds a temporary legacy-envelope shim: the current dispatcher sends
the args as a single KServe ``INPUT0`` BYTES item with ``output_type`` inside and
the variant as ``model_name``/``ca_only``/``soluble_model`` (no ``type``). The shim
translates that into the protwork-native shape (``type`` + ``model_id``). Once the
dispatcher emits the native ``parameters``+``type`` envelope (Phase 9), the shim is
a no-op and can be removed.
"""

from __future__ import annotations

import json
import logging

from protwork.model.router import InferenceRouter

from .. import config
from ..schemas import DEFAULT_VANILLA_VERSION, build_model_id, parse_model_id
from ..weights import WeightStore
from .generate import GenerateMethod
from .score import ScoreMethod

logger = logging.getLogger(__name__)


class ProteinMPNNRouter(InferenceRouter):
    """Serves ONE variant per deployment (esm/esmc convention).

    ``self.model_id`` (the ``MODEL_ID`` env) is the fully-qualified variant; ``setup``
    resolves it, loads that single checkpoint on the device, and the methods key under
    ``model_id``. Requires the dispatcher to route per fully-qualified ``model_id``
    (Phase 9) — the legacy base-``generate.proteinmpnn`` namespace fans all variants to
    one worker and is incompatible with this topology.
    """

    def setup(self) -> None:
        model_name, ca_only, soluble = parse_model_id(self.model_id)
        weight_store = WeightStore(
            config.MODELS_DIR, device=self.device, cache_dir=config.MODELS_CACHE_DIR
        )
        model = weight_store.get(model_name, ca_only=ca_only, soluble=soluble)  # load at setup
        deps = dict(
            model=model,
            model_id=self.model_id,
            device=self.device,
            artifacts_dir=config.ARTIFACTS_DIR,
        )
        self.register_method("score", ScoreMethod(**deps))
        self.register_method("generate", GenerateMethod(**deps))
        logger.info(
            "ProteinMPNNRouter ready: model_id=%s variant=(%s, ca_only=%s, soluble=%s) "
            "methods=%s models_dir=%s artifacts_dir=%s",
            self.model_id, model_name, ca_only, soluble,
            list(self.registry), config.MODELS_DIR, config.ARTIFACTS_DIR,
        )

    def preprocess(self, data: dict):
        return super().preprocess(self._normalize_envelope(data))

    @staticmethod
    def _normalize_envelope(data: dict) -> dict:
        """Map the legacy ``INPUT0`` envelope to the native ``type``+``model_id`` shape.

        Native requests (already carrying ``type``) pass through unchanged.

        LIMITATION: the legacy envelope is a SINGLE ``INPUT0`` BYTES item, so the
        framework sizes the request as 1 unit (``len(inputs[0].data)``) and slices our
        outputs back to 1 — it correctly handles only N=1 (one candidate / one sample).
        Multi-candidate score and multi-sample generate require the native envelope,
        where the units are the input data list (sequences for score; sequence_ids for
        generate, like poet) so request size == output count. That's the Phase 9
        dispatcher change; this shim is an N=1 bridge until then.
        """
        if "type" in data:
            return data
        if "INPUT0" not in data:
            raise ValueError(
                f"Request missing 'type' and no legacy INPUT0 envelope: keys={list(data)}"
            )
        raw = data["INPUT0"]
        if isinstance(raw, (list, tuple)):
            raw = raw[0]
        if isinstance(raw, bytes):
            raw = raw.decode()
        args = json.loads(raw)
        args["type"] = args.pop("output_type", "generate")
        if "model_id" not in args:
            model_name = args.pop("model_name", None) or DEFAULT_VANILLA_VERSION
            ca = bool(args.pop("ca_only", False))
            soluble = bool(args.pop("soluble_model", False))
            args["model_id"] = build_model_id(model_name, ca_only=ca, soluble=soluble)
        return args
