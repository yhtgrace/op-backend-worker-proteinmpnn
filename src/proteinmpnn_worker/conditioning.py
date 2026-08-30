"""Build ProteinMPNN conditioning dicts in-process (no subprocess / JSONL).

The legacy worker produced these dicts by writing CLI-string args, launching a
Python helper script as a subprocess, writing a JSONL file, then re-reading it.
This module inlines that pure dict-construction so it can feed ``tied_featurize``
directly. Each builder is keyed by the structure ``name`` (the same key
``tied_featurize`` looks up), exactly like the JSONL the helper scripts emitted.

Old → new mapping (logic preserved verbatim, just the subprocess/JSONL removed):

- ``helper_scripts/assign_fixed_chains.py``        → :func:`chain_id_dict`
- ``helper_scripts/make_fixed_positions_dict.py``  → :func:`fixed_positions_dict`
- ``helper_scripts/make_tied_positions_dict.py``   → :func:`tied_positions_dict`
- ``handler.compute`` inline ``json.dumps({job_id: ...})`` (omit/bias/pssm)
                                                   → :func:`omit_aa_dict` /
                                                     :func:`bias_by_res_dict` /
                                                     :func:`pssm_dict`
- run-script L158-162 (bias_AA_dict → array)       → :func:`bias_aas_np`

Inputs here are the already-parsed worker args (Python lists/dicts), so unlike the
helper scripts there is NO CLI position-string parsing (e.g. ``"1 2, 3 4"``) — the
worker schema already carries ``list[list[int]]``. Position values stay 1-indexed,
identical to what the scripts parsed. Only the default (non-``specify_non_fixed``)
branch of ``make_fixed_positions_dict`` and the ``homooligomer=0`` branch of
``make_tied_positions_dict`` are ported — the worker never used the other branches.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .constants import ALPHABET


def chain_id_dict(
    name: str, all_chains: list[str], chains_to_design: list[str]
) -> dict[str, tuple[list[str], list[str]]]:
    """``{name: (designed_chains, fixed_chains)}`` — replaces ``assign_fixed_chains.py``.

    ``fixed_chains`` is every parsed chain not in ``chains_to_design``. Caller only
    builds this when ``chains_to_design`` is set (mirrors the legacy handler, which
    ran the assign step only ``if args.chains_to_design``; otherwise the dict is
    ``None`` and ``tied_featurize`` designs all chains).
    """
    designed = list(chains_to_design)
    fixed = [c for c in all_chains if c not in designed]
    return {name: (designed, fixed)}


def fixed_positions_dict(
    name: str,
    all_chains: list[str],
    chains_to_design: list[str],
    fixed_positions: list[list[int]],
) -> dict[str, dict[str, list[int]]]:
    """``{name: {chain: [positions]}}`` — replaces ``make_fixed_positions_dict.py``.

    Default branch only: each designed chain gets its 1-indexed fixed-position list
    (parallel to ``chains_to_design``); every non-designed chain gets ``[]``.
    """
    if len(fixed_positions) != len(chains_to_design):
        raise ValueError(
            f"fixed_positions length ({len(fixed_positions)}) must match "
            f"chains_to_design length ({len(chains_to_design)})"
        )
    per_chain: dict[str, list[int]] = {}
    for chain, positions in zip(chains_to_design, fixed_positions):
        per_chain[chain] = list(positions)
    for chain in all_chains:
        if chain not in chains_to_design:
            per_chain[chain] = []
    return {name: per_chain}


def tied_positions_dict(
    name: str, chains_to_design: list[str], tie_positions: list[list[int]]
) -> dict[str, list[dict[str, list[int]]]]:
    """``{name: [{chain: [pos]}, ...]}`` — replaces ``make_tied_positions_dict.py``.

    ``homooligomer=0`` branch: ``tie_positions`` is one position-list per designed
    chain, all the same length (= number of tied groups). Group ``i`` ties
    ``tie_positions[j][i]`` across designed chain ``j``. Each position is wrapped in
    a one-element list, as ``tied_featurize`` expects.
    """
    if not tie_positions:
        return {name: []}
    n_groups = len(tie_positions[0])
    if any(len(p) != n_groups for p in tie_positions):
        raise ValueError("tie_positions: every chain must list the same number of tied positions")
    if len(tie_positions) != len(chains_to_design):
        raise ValueError(
            f"tie_positions length ({len(tie_positions)}) must match "
            f"chains_to_design length ({len(chains_to_design)})"
        )
    groups: list[dict[str, list[int]]] = []
    for i in range(n_groups):
        groups.append({chain: [tie_positions[j][i]] for j, chain in enumerate(chains_to_design)})
    return {name: groups}


def omit_aa_dict(
    name: str, omit_aas_per_chain_position: dict[str, list[tuple[list[int], str]]]
) -> dict[str, Any]:
    """``{name: omit_aas_per_chain_position}`` — replaces the inline ``omit_AA.jsonl`` build."""
    return {name: omit_aas_per_chain_position}


def bias_by_res_dict(
    name: str, aa_bias_per_position: dict[str, list[list[float]]]
) -> dict[str, Any]:
    """``{name: aa_bias_per_position}`` — replaces the inline ``bias_by_res.jsonl`` build."""
    return {name: aa_bias_per_position}


def pssm_dict(name: str, pssm: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
    """``{name: pssm}`` — replaces the inline ``pssm.jsonl`` build."""
    return {name: pssm}


def bias_aas_np(aa_bias_global: dict[str, float] | None) -> np.ndarray:
    """Per-alphabet global AA bias vector — replaces run-script L158-162.

    ``aa_bias_global`` maps single-letter AAs to a bias; absent AAs get 0.0.
    """
    arr = np.zeros(len(ALPHABET), dtype=np.float64)
    if aa_bias_global:
        for i, aa in enumerate(ALPHABET):
            if aa in aa_bias_global:
                arr[i] = aa_bias_global[aa]
    return arr
