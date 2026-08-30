"""Load ProteinMPNN variant weights from a local dir or S3 mirror, cached per variant.

Replaces the legacy approach (weights baked into the repo's ``ProteinMPNN/`` clone
and re-loaded from disk by every subprocess invocation). A single ``WeightStore`` is
built once at worker startup and holds each loaded variant on the device, so weights
are read at most once per variant for the worker's lifetime.

``models_dir`` is a root containing the upstream family folders
(``vanilla_model_weights/``, ``soluble_model_weights/``, ``ca_model_weights/``). It
can be a local path (dev: the ProteinMPNN clone) or an ``s3://`` URI (prod mirror,
``openprotein-pretrained-models-us-east-1``); remote reads are cached locally. This
``MODELS_DIR`` gate lets the worker ship with committed ``.pt`` until the S3 mirror
is populated (onboarding checklist), mirroring the POET worker's ``build_caching_fs``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import fsspec
import torch
from fsspec.implementations.cached import SimpleCacheFileSystem
from fsspec.implementations.dirfs import DirFileSystem

from . import native
from .vendor.proteinmpnn import protein_mpnn_utils as pmu

logger = logging.getLogger(__name__)


def _family_dir(ca_only: bool, soluble: bool) -> str:
    """Upstream weight-folder for a variant (run-script L44-55)."""
    if ca_only and soluble:
        raise ValueError("ca_only + soluble_model is not a valid ProteinMPNN variant")
    if ca_only:
        return "ca_model_weights"
    if soluble:
        return "soluble_model_weights"
    return "vanilla_model_weights"


def variant_relpath(model_name: str, *, ca_only: bool = False, soluble: bool = False) -> str:
    """Relative checkpoint path for a variant, e.g. ``vanilla_model_weights/v_48_020.pt``."""
    return f"{_family_dir(ca_only, soluble)}/{model_name}.pt"


def _build_fs(models_dir: str, cache_dir: str | None) -> DirFileSystem | SimpleCacheFileSystem:
    """fsspec filesystem rooted at ``models_dir``; cache remote reads locally.

    Local dirs are used directly (no pointless copy); remote URIs (e.g. ``s3://``)
    are wrapped in a local SimpleCacheFileSystem when ``cache_dir`` is given.
    """
    scheme = models_dir.split("://", 1)[0] if "://" in models_dir else "file"
    base = DirFileSystem(models_dir, fsspec.filesystem(scheme))
    if scheme == "file" or cache_dir is None:
        return base
    cache_storage = str(Path(cache_dir) / models_dir.removeprefix(f"{scheme}://"))
    return SimpleCacheFileSystem(fs=base, cache_storage=cache_storage)


class WeightStore:
    """Loads + caches ProteinMPNN variants on one device for a worker's lifetime."""

    def __init__(
        self,
        models_dir: str,
        *,
        device: torch.device,
        cache_dir: str | None = None,
        backbone_noise: float = 0.0,
    ) -> None:
        self.models_dir = models_dir
        self.device = device
        self.backbone_noise = backbone_noise
        self._fs = _build_fs(models_dir, cache_dir)
        self._cache: dict[tuple[str, bool, bool], pmu.ProteinMPNN] = {}

    def get(
        self, model_name: str, *, ca_only: bool = False, soluble: bool = False
    ) -> pmu.ProteinMPNN:
        """Return the (cached) loaded model for a variant, loading it on first use."""
        key = (model_name, ca_only, soluble)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        relpath = variant_relpath(model_name, ca_only=ca_only, soluble=soluble)
        logger.info("loading ProteinMPNN weights %s from %s", relpath, self.models_dir)
        with self._fs.open(relpath, "rb") as f:
            checkpoint = torch.load(f, map_location=self.device, weights_only=False)
        model = native.build_model_from_checkpoint(
            checkpoint, ca_only=ca_only, device=self.device, backbone_noise=self.backbone_noise
        )
        self._cache[key] = model
        return model
