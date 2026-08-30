"""In-process ProteinMPNN inference — the native replacement for the subprocess.

This module ports the numeric path of the vendored ``protein_mpnn_run.py`` (the
upstream run-script, plus the worker's ``--score_as_log_likelihood`` overlay)
into importable functions, so the worker can run ProteinMPNN directly instead of
shelling out. It deliberately mirrors the run-script call-for-call — same model
construction, same ``tied_featurize`` outputs, same per-request RNG draw order —
so native results match the upstream reference (the parity gate in the tests).

Conditioning-dict construction (chains/fixed/tied/omit/bias/pssm) and structure
loading from a ``MolecularComplex`` live elsewhere (``conditioning.py`` /
``model/base.py``); this module consumes the already-built dicts and a parsed PDB.

Scores are the **total log-likelihood over the loss mask**
(``-_scores(S, log_probs, m) * m.sum(-1)`` with ``m = mask*chain_M*chain_M_pos``),
matching the legacy ``--score_as_log_likelihood 1`` overlay. Larger (closer to 0)
is better. Inference runs in fp32 with ``augment_eps=0.0`` (backbone noise is
never wired, so the score is deterministic given the seed).
"""

from __future__ import annotations

import dataclasses
import random
from typing import Any

import numpy as np
import torch

from .constants import ALPHABET, ALPHABET_DICT
from .vendor.proteinmpnn import protein_mpnn_utils as pmu

__all__ = ["ALPHABET", "ALPHABET_DICT"]  # re-exported for callers that import from native

# Architecture constants — fixed by the released checkpoints (run-script L33-34).
HIDDEN_DIM = 128
NUM_LAYERS = 3


def seed_everything(seed: int) -> None:
    """Seed torch/np/random exactly as the run-script does (L29-31).

    Decode order (and thus the autoregressive score) depends on the RNG, so the
    seed must be set once before the per-request draw sequence to be reproducible.
    """
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def build_model_from_checkpoint(
    checkpoint: dict,
    *,
    ca_only: bool,
    device: torch.device,
    backbone_noise: float = 0.0,
) -> pmu.ProteinMPNN:
    """Construct a ProteinMPNN from an already-loaded checkpoint (run-script L180-183).

    Split out from :func:`load_model` so callers that fetch the checkpoint over
    fsspec (local or S3 mirror; see ``weights.py``) can reuse the construction.
    ``k_neighbors`` comes from the checkpoint (``num_edges``); ``augment_eps`` is
    the backbone noise, kept at 0.0 so scoring is deterministic.
    """
    model = pmu.ProteinMPNN(
        ca_only=ca_only,
        num_letters=21,
        node_features=HIDDEN_DIM,
        edge_features=HIDDEN_DIM,
        hidden_dim=HIDDEN_DIM,
        num_encoder_layers=NUM_LAYERS,
        num_decoder_layers=NUM_LAYERS,
        augment_eps=backbone_noise,
        k_neighbors=checkpoint["num_edges"],
    )
    model.to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def load_model(
    checkpoint_path: str,
    *,
    ca_only: bool,
    device: torch.device,
    backbone_noise: float = 0.0,
) -> pmu.ProteinMPNN:
    """Load + construct a ProteinMPNN from a local checkpoint path (tests / dev).

    ``weights_only=False`` because the checkpoints bundle non-tensor metadata
    (``num_edges``, ``noise_level``) alongside ``model_state_dict``; the weights
    come from our trusted vendored mirror.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    return build_model_from_checkpoint(
        checkpoint, ca_only=ca_only, device=device, backbone_noise=backbone_noise
    )


@dataclasses.dataclass
class Featurized:
    """Output of ``tied_featurize`` for one (batched) structure.

    Field order matches the unpack at ``protein_mpnn_run.py:236``. Tensors are on
    the model device; the list-of-lists fields carry per-batch chain bookkeeping
    used to reassemble multichain output.
    """

    X: torch.Tensor
    S: torch.Tensor
    mask: torch.Tensor
    lengths: Any
    chain_M: torch.Tensor
    chain_encoding_all: torch.Tensor
    chain_list_list: list
    visible_list_list: list
    masked_list_list: list
    masked_chain_length_list_list: list
    chain_M_pos: torch.Tensor
    omit_AA_mask: torch.Tensor
    residue_idx: torch.Tensor
    dihedral_mask: torch.Tensor
    tied_pos_list_of_lists_list: list
    pssm_coef: torch.Tensor
    pssm_bias: torch.Tensor
    pssm_log_odds_all: torch.Tensor
    bias_by_res_all: torch.Tensor
    tied_beta: torch.Tensor


def featurize(
    pdb_dict_list: list[dict],
    device: torch.device,
    *,
    chain_id_dict: dict | None = None,
    fixed_positions_dict: dict | None = None,
    omit_AA_dict: dict | None = None,
    tied_positions_dict: dict | None = None,
    pssm_dict: dict | None = None,
    bias_by_res_dict: dict | None = None,
    ca_only: bool = False,
    batch_copies: int = 1,
) -> Featurized:
    """Pack a parsed structure into model tensors via ``tied_featurize``.

    ``pdb_dict_list`` is the output of :func:`parse_pdb` (one entry). The protein
    is deep-copied ``batch_copies`` times to mirror the run-script's ``BATCH_COPIES``
    (the worker uses 1).
    """
    import copy

    protein = pdb_dict_list[0]
    batch_clones = [copy.deepcopy(protein) for _ in range(batch_copies)]
    out = pmu.tied_featurize(
        batch_clones,
        device,
        chain_id_dict,
        fixed_positions_dict,
        omit_AA_dict,
        tied_positions_dict,
        pssm_dict,
        bias_by_res_dict,
        ca_only=ca_only,
    )
    return Featurized(*out)


def parse_pdb(path: str, *, ca_only: bool = False) -> list[dict]:
    """Parse a PDB file into ProteinMPNN's dict form (vendored ``parse_PDB``).

    Used for tests / parity against the run-script. The production worker builds
    the equivalent dict from a ``MolecularComplex`` instead (see ``model/base.py``).
    """
    return pmu.parse_PDB(path, ca_only=ca_only)


def _total_ll(S: torch.Tensor, log_probs: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """Total log-likelihood over ``mask`` — the ``--score_as_log_likelihood`` overlay.

    ``score = -mean_NLL * mask.sum(-1)`` (run-script L260-261). Larger is better.
    """
    scores = pmu._scores(S, log_probs, mask)
    scores = -scores * mask.sum(dim=-1)
    return scores.cpu().data.numpy()


def encode_sequence(seq: str, device: torch.device) -> torch.Tensor:
    """Encode an AA string into ProteinMPNN token ids (run-script L253)."""
    return torch.tensor([ALPHABET_DICT[aa] for aa in seq], device=device)


@torch.no_grad()
def score_sequences(
    model: pmu.ProteinMPNN,
    feat: Featurized,
    sequences: list[str],
    *,
    device: torch.device,
    seed: int,
) -> list[float]:
    """Score candidate ``sequences`` against the structure (mirrors score_only).

    Replicates ``protein_mpnn_run.py`` score_only for ``batch_size=1`` / one decode:
    overwrite ``S`` per candidate and score it. Returns one total-log-likelihood per
    candidate (loss-mask scoped), in order.

    Each candidate is the full-structure sequence in ``S`` (chain) order. Multichain
    candidates are ``:``-delimited per chain (the inverse-folding API convention); the
    delimiters are stripped here before encoding (matching the legacy worker's
    ``':'``→``'/'`` + the run-script's ``parse_fasta(omit=['/'])``). The caller keeps the
    RAW delimited candidate for the storage key/payload — only the model input is stripped.
    """
    X, mask = feat.X, feat.mask
    chain_M, chain_M_pos = feat.chain_M, feat.chain_M_pos
    residue_idx, chain_encoding_all = feat.residue_idx, feat.chain_encoding_all
    mask_for_loss = mask * chain_M * chain_M_pos

    n_residues = int(feat.S.shape[1])
    scores: list[float] = []
    for raw_seq in sequences:
        # Strip multichain chain delimiters (API uses ':'; the legacy worker converted
        # ':'->'/' and the run-script's parse_fasta(omit=['/']) dropped them). The
        # concatenated candidate must line up with the featurized structure (S order).
        seq = raw_seq.replace(":", "").replace("/", "")
        if len(seq) != n_residues:
            raise ValueError(
                f"score candidate length {len(seq)} (after removing chain delimiters) does "
                f"not match the structure's {n_residues} residues"
            )
        S = feat.S.clone()
        encoded = encode_sequence(seq, device)[None, :].repeat(X.shape[0], 1)
        S[:, : encoded.shape[1]] = encoded
        # ProteinMPNN scores a sequence along a RANDOM decode order, so the score
        # depends on that order. To make the cached score a pure, reproducible
        # function of (structure, sequence, seed) — independent of process history
        # and safe under concurrent requests — derive the decode-order draw from a
        # dedicated Generator seeded with `seed`, reset per candidate so every
        # candidate is scored under the same order. (This is NOT bit-comparable to
        # the upstream run-script, which seeds the global RNG before model
        # construction; that stream can't be reproduced by a long-lived worker.)
        g = torch.Generator(device=device).manual_seed(seed)
        randn = torch.randn(chain_M.shape, generator=g, device=device)
        log_probs = model(
            X, S, mask, chain_M * chain_M_pos, residue_idx, chain_encoding_all, randn
        )
        total = _total_ll(S, log_probs, mask_for_loss)
        scores.append(float(total.mean()))
    return scores


def _reassemble_chains(
    seq: str, masked_chain_length_list: list[int], masked_list: list
) -> str:
    """Reorder per-chain segments into masked order and join with ``/``.

    Reproduces ``protein_mpnn_run.py:397-410`` (the generate-branch sequence
    reassembly). Caller converts ``/`` → ``:`` for the API contract.
    """
    start = 0
    list_of_AAs = []
    for mask_l in masked_chain_length_list:
        end = start + mask_l
        list_of_AAs.append(seq[start:end])
        start = end
    seq = "".join(list(np.array(list_of_AAs)[np.argsort(masked_list)]))
    l0 = 0
    for mc_length in list(np.array(masked_chain_length_list)[np.argsort(masked_list)])[:-1]:
        l0 += mc_length
        seq = seq[:l0] + "/" + seq[l0:]
        l0 += 1
    return seq


@dataclasses.dataclass
class GeneratedSample:
    """One sampled design.

    ``seq`` is the designed chains, ``/``-separated in ``designed_chain_ids`` order
    (the caller maps segments back to chains, restores trimmed termini, and joins the
    full complex with ``:``). ``designed_chain_ids`` is the sorted masked-chain list.
    """

    seq: str
    score: float
    global_score: float
    seq_recovery: float
    designed_chain_ids: list[str]


@torch.no_grad()
def generate(
    model: pmu.ProteinMPNN,
    feat: Featurized,
    *,
    num_sequences: int,
    temperature: float,
    device: torch.device,
    seed: int,
    omit_AAs_np: np.ndarray,
    bias_AAs_np: np.ndarray,
    pssm_multi: float = 0.0,
    pssm_log_odds_flag: bool = False,
    pssm_threshold: float = 0.0,
    pssm_bias_flag: bool = False,
) -> list[GeneratedSample]:
    """Sample ``num_sequences`` designs (mirrors the generate branch L312-415).

    ``batch_size=1``: seed once, then for each sample draw ``randn`` →
    ``sample``/``tied_sample`` → forward with the sampled decode order → total-LL.
    ``tied_sample`` is used iff the featurization carries tied positions. Returns
    per-sample ``/``-separated sequences with scores, in draw order.
    """
    X, mask = feat.X, feat.mask
    chain_M, chain_M_pos = feat.chain_M, feat.chain_M_pos
    residue_idx, chain_encoding_all = feat.residue_idx, feat.chain_encoding_all
    mask_for_loss = mask * chain_M * chain_M_pos
    pssm_log_odds_mask = (feat.pssm_log_odds_all > pssm_threshold).float()
    # tied_featurize populates tied_pos_list_of_lists_list[0] only when tied
    # positions were supplied → drives sample vs tied_sample.
    tied = bool(feat.tied_pos_list_of_lists_list and feat.tied_pos_list_of_lists_list[0])
    # Designed chains in segment order (matches _reassemble_chains' argsort).
    designed_chain_ids = sorted(feat.masked_list_list[0])

    # Reseed the global RNG right before the sampling loop so generation is
    # reproducible for a given seed regardless of process history (the model is
    # built once at startup; reseeding here makes that init's RNG draw irrelevant).
    # NOTE: upstream's model.sample()/multinomial use the GLOBAL torch RNG, so this
    # is not concurrency-safe across simultaneous generate requests in one process
    # — the serving layer must serialize generate or pin one request per worker
    # (revisit when wiring LitServe batching).
    seed_everything(seed)

    results: list[GeneratedSample] = []
    for _ in range(num_sequences):
        randn = torch.randn(chain_M.shape, device=X.device)
        common = dict(
            mask=mask,
            temperature=temperature,
            omit_AAs_np=omit_AAs_np,
            bias_AAs_np=bias_AAs_np,
            chain_M_pos=chain_M_pos,
            omit_AA_mask=feat.omit_AA_mask,
            pssm_coef=feat.pssm_coef,
            pssm_bias=feat.pssm_bias,
            pssm_multi=pssm_multi,
            pssm_log_odds_flag=bool(pssm_log_odds_flag),
            pssm_log_odds_mask=pssm_log_odds_mask,
            pssm_bias_flag=bool(pssm_bias_flag),
            bias_by_res=feat.bias_by_res_all,
        )
        if not tied:
            sample_dict = model.sample(
                X, randn, feat.S, chain_M, chain_encoding_all, residue_idx, **common
            )
        else:
            sample_dict = model.tied_sample(
                X,
                randn,
                feat.S,
                chain_M,
                chain_encoding_all,
                residue_idx,
                tied_pos=feat.tied_pos_list_of_lists_list[0],
                tied_beta=feat.tied_beta,
                **common,
            )
        S_sample = sample_dict["S"]
        log_probs = model(
            X,
            S_sample,
            mask,
            chain_M * chain_M_pos,
            residue_idx,
            chain_encoding_all,
            randn,
            use_input_decoding_order=True,
            decoding_order=sample_dict["decoding_order"],
        )
        score = float(_total_ll(S_sample, log_probs, mask_for_loss).mean())
        global_score = float(_total_ll(S_sample, log_probs, mask).mean())
        # batch_copies == 1 → take index 0.
        recovery = torch.sum(
            torch.sum(
                torch.nn.functional.one_hot(feat.S[0], 21)
                * torch.nn.functional.one_hot(S_sample[0], 21),
                axis=-1,
            )
            * mask_for_loss[0]
        ) / torch.sum(mask_for_loss[0])
        raw_seq = pmu._S_to_seq(S_sample[0], chain_M[0])
        seq = _reassemble_chains(
            raw_seq,
            feat.masked_chain_length_list_list[0],
            feat.masked_list_list[0],
        )
        results.append(
            GeneratedSample(
                seq=seq,
                score=score,
                global_score=global_score,
                seq_recovery=float(recovery.detach().cpu().numpy()),
                designed_chain_ids=designed_chain_ids,
            )
        )
    return results


def omit_aas_array(omit_aas: str = "X") -> np.ndarray:
    """Boolean-as-float membership mask over ``ALPHABET`` (run-script L67)."""
    return np.array([aa in omit_aas for aa in ALPHABET]).astype(np.float32)
