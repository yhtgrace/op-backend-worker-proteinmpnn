"""``generate`` inference method: sample sequences for a structure's X-masked positions.

Replaces the legacy ``generate`` branch of ``handler.compute``/``postprocess`` (which
shelled out to ``protein_mpnn_run.py`` then parsed the FASTA). Native sampling lives in
``native.generate``; this method handles request plumbing, the generate-only
conditioning args, and reassembling the full multichain output:

- designed chains get their sampled sequence (restored to the original chain length if
  ``parse_PDB`` trimmed terminal residues), fixed chains keep their original sequence,
- the full complex is joined ``:``-delimited over chains in sorted id order,
- stored at ``sequences/{model_id}/{job_id}/{start_index+i}/generate`` with payload
  ``"{sequence},{log_likelihood}"`` (byte-identical to the legacy ``GenerateResult``).

Generate is not content-addressed (job_id-keyed) and not expected to be reproducible
across submissions: the dispatcher sends a per-batch seed (random base unless the user
pins one), so default output varies — matching the legacy behavior.
"""

from __future__ import annotations

import dataclasses
import random
from collections.abc import Iterator

import numpy as np
from openprotein import MolecularComplex
from protwork.inference import InferenceMethod
from protwork.inference.foundational.method import ScoreOutput
from protwork.outputs import Output

from .. import conditioning, indexing, native
from ..results import generate_key
from ..schemas import ProteinMPNNGenerateInputs
from . import base
from .base import StructureData


def assemble_full_sequence(
    proteins: dict,
    parsed_seqs: dict[str, str],
    designed_chain_ids: list[str],
    segments: list[str],
) -> str:
    """Build the full ``:``-joined complex sequence from sampled designed segments.

    Ported from the legacy generate postprocess: start from each chain's original
    sequence, replace designed chains with their sampled segment (restoring trimmed
    termini via :func:`indexing.restore_designed_sequence_to_original_length`), and
    join all chains in sorted id order.
    """
    final = {chain: proteins[chain].sequence.decode() for chain in proteins}
    for chain, seg in zip(designed_chain_ids, segments, strict=True):
        original = final[chain]
        if len(seg) != len(original):
            seg = indexing.restore_designed_sequence_to_original_length(
                original_sequence=original,
                parsed_sequence=parsed_seqs[chain],
                designed_sequence=seg,
                chain_id=chain,
            )
        final[chain] = seg
    return ":".join(final[chain] for chain in sorted(final))


@dataclasses.dataclass
class GenerateState:
    """Per-request scalars threaded through compute/postprocess.

    The model + ``model_id`` are per-deployment (held on the method); only
    request-specific data lives here.
    """

    job_id: str
    start_index: int
    complex_: MolecularComplex
    parsed: list[dict]
    n_sequences: int
    temperature: float
    seed: int
    omit_AAs_np: object  # np.ndarray
    bias_AAs_np: object  # np.ndarray
    pssm_multi: float = 0.0
    pssm_log_odds_flag: bool = False
    pssm_threshold: float = 0.0
    pssm_bias_flag: bool = False


class GenerateMethod(
    base.MethodBase,
    InferenceMethod[ProteinMPNNGenerateInputs, StructureData, GenerateState, list],
):
    input_schema = ProteinMPNNGenerateInputs

    def preprocess(self, inputs: ProteinMPNNGenerateInputs) -> tuple[StructureData, GenerateState]:
        complex_ = base.load_complex(inputs.query_path, self.artifacts_dir)
        base.validate_backbone(complex_, self.ca_only)
        parsed, name = base.parsed_from_complex(complex_, self.ca_only)
        # Design A: generate requires X-masked designable positions (no chains override).
        chains, fixed = base.autodetect_designable(complex_, require_designable=True)
        feat = base.build_features(
            parsed, name, self.device,
            ca_only=self.ca_only, chains_to_design=chains, fixed_positions=fixed,
            tie_positions=inputs.tie_positions,
            omit_aas_per_chain_position=inputs.omit_aas_per_chain_position,
            aa_bias_per_position=inputs.aa_bias_per_position,
            pssm=inputs.pssm,
        )
        # omit "X" by default (run-script default); an explicit omit list replaces it.
        omit = "".join(inputs.omit_aas_global) if inputs.omit_aas_global else "X"
        seed = inputs.seed if inputs.seed is not None else random.randint(0, 2**31 - 1)
        state = GenerateState(
            job_id=inputs.job_id,
            start_index=inputs.start_index,
            complex_=complex_,
            parsed=parsed,
            n_sequences=inputs.n_sequences,
            temperature=inputs.temperature,
            seed=seed,
            omit_AAs_np=native.omit_aas_array(omit),
            bias_AAs_np=conditioning.bias_aas_np(inputs.aa_bias_global),
            pssm_multi=inputs.pssm_multi,
            pssm_log_odds_flag=inputs.pssm_log_odds,
            pssm_threshold=inputs.pssm_threshold,
            pssm_bias_flag=inputs.pssm_bias,
        )
        return StructureData([feat]), state

    def compute(
        self, data: StructureData, state: GenerateState
    ) -> Iterator[tuple[StructureData, GenerateState, list]]:
        samples = native.generate(
            self.model, data.feats[0],
            num_sequences=state.n_sequences, temperature=state.temperature,
            device=self.device, seed=state.seed,
            omit_AAs_np=state.omit_AAs_np, bias_AAs_np=state.bias_AAs_np,
            pssm_multi=state.pssm_multi, pssm_log_odds_flag=state.pssm_log_odds_flag,
            pssm_threshold=state.pssm_threshold, pssm_bias_flag=state.pssm_bias_flag,
        )
        yield data, state, samples

    def postprocess(
        self, data: StructureData, state: GenerateState, results: list
    ) -> tuple[Output | None, ...]:
        parsed_seqs = indexing.chain_sequences_from_record(state.parsed[0])
        proteins = state.complex_.proteins
        sequences: list[str] = []
        scores: list[float] = []
        keys: list[str] = []
        for i, sample in enumerate(results):
            sequences.append(
                assemble_full_sequence(
                    proteins, parsed_seqs, sample.designed_chain_ids, sample.seq.split("/")
                )
            )
            scores.append(sample.score)
            keys.append(generate_key(self.model_id, state.job_id, state.start_index + i))
        return (
            ScoreOutput(
                name="generate",
                data=np.asarray(scores, dtype=np.float32),
                sequences=sequences,
                key=keys,
            ),
        )
