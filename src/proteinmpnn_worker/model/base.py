"""Shared preprocessing for the ProteinMPNN inference methods.

Consolidates what the legacy ``handler.preprocess`` did before dispatching to a
subprocess: fetch the query structure, convert it to a parsed ProteinMPNN record,
auto-detect designable positions from X-masked residues, build the conditioning
dicts, and featurize — all in-process. ``score`` and ``generate`` (model/score.py,
model/generate.py) share this and differ only in the compute/postprocess step.

Per-request data is split per the protwork InferenceMethod contract: the structure
tensors (``Featurized``) ride in ``D`` (a length-1 :class:`StructureData`, one
structure per request — no cross-request batching of variable-length structures),
while request scalars (model, ids, sampling args) ride in the method's state ``S``.
"""

from __future__ import annotations

import dataclasses
import logging
import tempfile
from pathlib import Path
from typing import Optional

import fsspec
import numpy as np
import torch
from openprotein import MolecularComplex

from .. import conditioning, indexing, native

logger = logging.getLogger(__name__)

# Score determinism contract (#337): force a fixed seed + single decode sample so the
# content-addressed blob is reproducible from its inputs.
SCORE_SEED = 42
SCORE_N_SEQUENCES = 1


def load_complex(query_path: str, artifacts_dir: str) -> MolecularComplex:
    """Fetch the query structure (local or remote) into a ``MolecularComplex``.

    Mirrors the legacy fetch: rewrite the prompt-service ``.npz`` suffix to ``.cif``,
    read the bytes via fsspec (``scheme://`` direct, else under ``artifacts_dir``),
    and let gemmi/openprotein auto-detect the format from a suffixed temp file.
    """
    query_path = query_path.replace(".npz", ".cif")
    if "://" in query_path:
        fs, path = fsspec.core.url_to_fs(query_path)
        content = fs.cat_file(path)
    else:
        fs, root = fsspec.core.url_to_fs(artifacts_dir)
        content = fs.cat_file(f"{root}/{query_path}")
    suffix = Path(query_path).suffix or ".cif"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(content)
        tmp.flush()
        return MolecularComplex.from_filepath(tmp.name)


def parsed_from_complex(complex_: MolecularComplex, ca_only: bool) -> tuple[list[dict], str]:
    """Convert a complex to ProteinMPNN's parsed record via PDB + ``parse_PDB``.

    Returns ``(pdb_dict_list, name)``; ``name`` is the key ``tied_featurize`` and the
    conditioning dicts are keyed by.
    """
    # openprotein renamed make_pdb_string() -> to_string(format="pdb"); prefer the new
    # API, fall back for older openprotein pins.
    to_string = getattr(complex_, "to_string", None)
    pdb_str = to_string(format="pdb") if to_string is not None else complex_.make_pdb_string()
    with tempfile.NamedTemporaryFile(suffix=".pdb") as tmp:
        tmp.write(pdb_str.encode())
        tmp.flush()
        parsed = native.parse_pdb(tmp.name, ca_only=ca_only)
    return parsed, parsed[0]["name"]


def autodetect_designable(
    complex_: MolecularComplex, *, require_designable: bool
) -> tuple[Optional[list[str]], Optional[list[list[int]]]]:
    """Infer ``(chains_to_design, fixed_positions)`` from X-masked residues.

    Ported from the legacy ``_parse_query_model_defaults``: a chain with any literal
    ``X`` residue is designable; its non-``X`` positions (1-indexed) are fixed. If no
    chain has X, returns ``(None, None)`` (featurize then designs the whole complex).
    ``require_designable=True`` (generate) raises when nothing is designable — score
    passes ``False`` (it can score a full structure).
    """
    chains_with_x: dict[str, list[int]] = {}
    for chain_id, protein in complex_.proteins.items():
        fixed = [i + 1 for i, res in enumerate(protein.sequence.decode()) if res != "X"]
        has_x = any(res == "X" for res in protein.sequence.decode())
        if has_x:
            chains_with_x[chain_id] = fixed
    if not chains_with_x:
        if require_designable:
            raise ValueError(
                "No designable positions found: mark designable positions with X in the "
                "input sequence (chains_to_design/fixed_positions are not accepted)."
            )
        return None, None
    chains = list(chains_with_x.keys())
    fixed_positions = [chains_with_x[c] for c in chains]
    return chains, fixed_positions


def validate_backbone(complex_: MolecularComplex, ca_only: bool) -> None:
    """Reject input-structure / model atom-content mismatches before featurizing.

    NOTE: ideally this is caught BEFORE the job is dispatched — at the SDK or the
    dispatcher (the fail-fast validation ladder; the onboarding rule that a dispatched
    job must not fail on bad input). The worker re-checks here as the backstop because
    the queue is a trust boundary and ``parse_PDB`` would otherwise NaN-fill the missing
    atoms silently.

    Atom slots (openprotein ``coordinates``, matching the legacy worker): 0=N, 1=CA,
    2=C, 3=CB, 4=O. A full (non-ca_only) model needs the N/CA/C/O backbone — a CA-only
    structure would featurize to NaN coords and silently yield NaN scores, so we RAISE.
    A CA-only model uses only CA, so a full structure's extra atoms are dropped — we
    only WARN (CA-only scoring is still valid).
    """
    for chain_id, protein in complex_.proteins.items():
        coords = np.asarray(protein.coordinates)
        if np.all(np.isnan(coords[:, 1])):  # CA slot
            raise ValueError(f"chain {chain_id!r}: input structure has no CA coordinates")
        ca_only_structure = np.all(np.isnan(coords[:, [0, 2, 4]]))  # N/C/O all missing
        if not ca_only and ca_only_structure:
            raise ValueError(
                f"chain {chain_id!r}: input structure has CA-only coordinates but this "
                f"model requires the full N/CA/C/O backbone — submit CA-only structures "
                f"to a CA-only (proteinmpnn_ca_*) model variant."
            )
        if ca_only and not ca_only_structure:
            logger.warning(
                "CA-only model: input chain %r has a full backbone; ignoring non-CA atoms.",
                chain_id,
            )


def build_features(
    parsed: list[dict],
    name: str,
    device: torch.device,
    *,
    ca_only: bool,
    chains_to_design: Optional[list[str]],
    fixed_positions: Optional[list[list[int]]],
    tie_positions: Optional[list[list[int]]] = None,
    omit_aas_per_chain_position: Optional[dict] = None,
    aa_bias_per_position: Optional[dict] = None,
    pssm: Optional[dict] = None,
) -> native.Featurized:
    """Validate + normalize conditioning, then ``tied_featurize`` (shared score/generate).

    chains/fixed are the auto-detected values (drift-tolerant: out-of-range auto
    positions are dropped). tie/omit/bias/pssm are generate-only (``None`` for score).
    """
    record = parsed[0]
    chain_lengths = indexing.chain_lengths_from_record(record)
    all_chains = sorted(chain_lengths)

    chain_id_d = fixed_pos_d = tied_d = omit_d = bias_d = pssm_d = None

    if chains_to_design:
        indexing.validate_chains_exist(chains_to_design, chain_lengths)
        chain_id_d = conditioning.chain_id_dict(name, all_chains, chains_to_design)
        if fixed_positions is not None:
            fixed_positions, _ = indexing.normalize_design_positions(
                field_name="fixed_positions",
                chains_to_design=chains_to_design,
                per_chain_positions=fixed_positions,
                chain_lengths=chain_lengths,
                auto_filter_out_of_range=True,  # auto-detected → tolerate sequence/structure drift
            )
            fixed_pos_d = conditioning.fixed_positions_dict(
                name, all_chains, chains_to_design, fixed_positions
            )
        if tie_positions:
            tie_positions, _ = indexing.normalize_design_positions(
                field_name="tie_positions",
                chains_to_design=chains_to_design,
                per_chain_positions=tie_positions,
                chain_lengths=chain_lengths,
                auto_filter_out_of_range=False,
            )
            tied_d = conditioning.tied_positions_dict(name, chains_to_design, tie_positions)

    if omit_aas_per_chain_position:
        omit_aas_per_chain_position = indexing.normalize_omit_aas_per_chain_position(
            omit_aas_per_chain_position=omit_aas_per_chain_position, chain_lengths=chain_lengths
        )
        omit_d = conditioning.omit_aa_dict(name, omit_aas_per_chain_position)
    if aa_bias_per_position:
        indexing.validate_aa_bias_per_position(
            aa_bias_per_position=aa_bias_per_position, chain_lengths=chain_lengths
        )
        bias_d = conditioning.bias_by_res_dict(name, aa_bias_per_position)
    if pssm:
        pssm_d = conditioning.pssm_dict(name, pssm)

    return native.featurize(
        parsed,
        device,
        chain_id_dict=chain_id_d,
        fixed_positions_dict=fixed_pos_d,
        omit_AA_dict=omit_d,
        tied_positions_dict=tied_d,
        pssm_dict=pssm_d,
        bias_by_res_dict=bias_d,
        ca_only=ca_only,
    )


@dataclasses.dataclass
class StructureData:
    """A length-1 ``RecursiveSequence`` carrying one request's featurized structure.

    One structure per request (we loop candidates/samples inside ``compute``), so the
    batch axis is always length 1; slicing returns the same wrapper type.
    """

    feats: list[native.Featurized]

    def __len__(self) -> int:
        return len(self.feats)

    def __getitem__(self, key):
        if isinstance(key, int):
            key = slice(key, key + 1)
        return StructureData(self.feats[key])


class MethodBase:
    """Shared dependencies for the score/generate inference methods.

    One variant per deployment (esm/esmc convention): the router loads the single
    ``MODEL_ID`` variant in ``setup()`` and hands the held model + its ``model_id`` to
    each method, so ``preprocess`` never loads weights or resolves a variant per
    request. ``ca_only`` is derived from ``model_id`` (the single source of truth — it
    encodes the variant, e.g. ``proteinmpnn_ca_v_48_002``), not passed separately.
    """

    def __init__(
        self,
        *,
        model: "native.pmu.ProteinMPNN",
        model_id: str,
        device: torch.device,
        artifacts_dir: str,
    ):
        from ..schemas import parse_model_id

        self.model = model
        self.model_id = model_id
        _, self.ca_only, _ = parse_model_id(model_id)
        self.device = device
        self.artifacts_dir = artifacts_dir
