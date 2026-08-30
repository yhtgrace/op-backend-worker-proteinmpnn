"""Vendored ProteinMPNN model code (MIT, (c) 2022 Justas Dauparas).

Copied verbatim from dauparas/ProteinMPNN so the worker can run inference
in-process instead of cloning the repo and shelling out to its scripts.

VENDORED_FROM: https://github.com/dauparas/ProteinMPNN
COMMIT:        8907e6671bfbfc92303b5f79c4b5e6ce47cdef57  (2023-06-27)
FILE:          protein_mpnn_utils.py  (verbatim, unmodified)
LICENSE:       MIT — see ./LICENSE (must ship with copies)

The ``--score_as_log_likelihood`` overlay that the legacy worker patched into
``protein_mpnn_run.py`` is NOT copied here; that logic lives in
``proteinmpnn_worker.native`` (total log-likelihood over the loss mask).

To re-sync with a newer upstream commit: re-copy ``protein_mpnn_utils.py`` and
``LICENSE``, then bump COMMIT above and re-run the parity tests.
"""

from .protein_mpnn_utils import (  # noqa: F401
    ProteinMPNN,
    _scores,
    _S_to_seq,
    parse_PDB,
    tied_featurize,
)

__all__ = [
    "ProteinMPNN",
    "_scores",
    "_S_to_seq",
    "parse_PDB",
    "tied_featurize",
]
