from dataclasses import dataclass, field
from enum import Enum
from inspect import signature
from typing import Dict, List, Literal, Optional, Set

from openprotein import MolecularComplex
from protwork.utils.types import FactoryDataclass


class ModelName(Enum):
    """Available ProteinMPNN model variants."""

    V_48_002 = "v_48_002"
    V_48_010 = "v_48_010"
    V_48_020 = "v_48_020"
    V_48_030 = "v_48_030"


class ProbabilitiesOutputMode(Enum):
    """Options for probability outputs."""

    NONE = "none"
    PER_POSITION = "per_position"  # --save_probs
    CONDITIONAL = "conditional"  # --conditional_probs_only
    CONDITIONAL_BACKBONE = "conditional_backbone"  # --conditional_probs_only_backbone
    UNCONDITIONAL = "unconditional"  # --unconditional_probs_only


@dataclass(kw_only=True)
class ProteinMPNNArgs:
    # Required
    id: str  # batch id for logging
    job_id: str  # job id to save all sequences under if generate
    query_path: str  # path to query
    query_model: MolecularComplex | None = None
    output_type: Literal["generate", "score"] = "generate"

    # generate start index
    start_index: int = 0

    # score sequences
    sequences: Optional[List[str]] = None

    # Optional
    model_name: ModelName = ModelName.V_48_020
    ca_only: bool = False
    soluble_model: bool = False

    n_sequences: int = 1
    temperature: float = 0.1
    backbone_noise: float = 0.0

    chains_to_design: Optional[List[str]] = None
    fixed_positions: Optional[List[List[int]]] = None

    # e.g. ["A", "C"]
    omit_aas_global: Optional[List[str]] = None

    # e.g.
    # {"5TTA": {"A": [[[1, 2, 3, 7, 8, 9, 22, 25, 33], "GPL"], [[40, 41, 42, 43], "WC"], [[50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149], "ACEFGHIKLMNRSTVWYX"], [[160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199], "FGHIKLPQDMNRSTVWYX"]], "B": []}, "3LIS": {"A": [], "B": []}}
    omit_aas_per_chain_position: Optional[Dict[str, List[tuple[List[int], str]]]] = None

    aa_bias_global: Optional[Dict[str, float]] = None
    aa_bias_per_position: Optional[Dict[str, List[List[float]]]] = None

    pssm: Optional[Dict[str, Dict[str, List[float]]]] = (
        None  # { "A": {"pssm_coef": [float], "pssm_bias": [float], "pssm_log_odds": [float]}, ... }
    )
    pssm_multi: float = 0.0
    pssm_threshold: float = 0.0
    pssm_log_odds: bool = False
    pssm_bias: bool = False

    tie_positions: Optional[List[List[int]]] = None

    input_sequences: Optional[List[str]] = None  # if output_type == score

    probabilities_output_mode: ProbabilitiesOutputMode = ProbabilitiesOutputMode.NONE

    seed: Optional[int] = None

    @classmethod
    def from_kwargs(cls, **kwargs):
        # Get the fields defined in the dataclass
        cls_fields = {field for field in signature(cls).parameters}

        # Filter kwargs to include only those corresponding to dataclass fields
        native_args = {name: val for name, val in kwargs.items() if name in cls_fields}

        return cls(**native_args)


# ---------------------------------------------------------------------------
# Design A (issue #337): fully-qualified, ESM-style model ids + split schemas.
#
# NOTE: ``ProteinMPNNArgs`` above is the LEGACY monolithic schema still imported by
# the legacy ``handler.py``; it is removed when that handler is deleted (Phase 7).
# The router (Phase 5+) registers two methods, each with its own schema below.
#
# The model variant lives in ``model_id`` (and the storage-key path), NOT in the
# ``params_id`` hash. ``parse_model_id`` maps an id -> (model_name, ca_only, soluble);
# ``build_model_id`` is the inverse, used by the legacy-envelope shim to translate the
# current dispatcher's model_name/ca_only/soluble_model fields into a model_id.
# ---------------------------------------------------------------------------

DEFAULT_VANILLA_VERSION = "v_48_020"
DEFAULT_SOLUBLE_VERSION = "v_48_020"

_VANILLA_VERSIONS = {"v_48_002", "v_48_010", "v_48_020", "v_48_030"}
_SOLUBLE_VERSIONS = {"v_48_010", "v_48_020"}
_CA_VERSIONS = {"v_48_002", "v_48_010", "v_48_020"}

MODEL_ID_ALIASES = {
    "proteinmpnn": f"proteinmpnn_{DEFAULT_VANILLA_VERSION}",
    "solublempnn": f"solublempnn_{DEFAULT_SOLUBLE_VERSION}",
}


def parse_model_id(model_id: str) -> tuple[str, bool, bool]:
    """Resolve a fully-qualified ``model_id`` -> ``(model_name, ca_only, soluble_model)``.

    Accepts the back-compat aliases ``proteinmpnn``/``solublempnn`` (→ default version).
    Validates the version is offered for that family (raises otherwise).
    """
    mid = MODEL_ID_ALIASES.get(model_id, model_id)
    if mid.startswith("proteinmpnn_ca_"):
        version, ca_only, soluble, allowed = mid[len("proteinmpnn_ca_"):], True, False, _CA_VERSIONS
    elif mid.startswith("solublempnn_"):
        version, ca_only, soluble, allowed = mid[len("solublempnn_"):], False, True, _SOLUBLE_VERSIONS
    elif mid.startswith("proteinmpnn_"):
        version, ca_only, soluble, allowed = mid[len("proteinmpnn_"):], False, False, _VANILLA_VERSIONS
    else:
        raise ValueError(f"Unknown ProteinMPNN model_id: {model_id!r}")
    if version not in allowed:
        raise ValueError(
            f"model_id {model_id!r}: version {version!r} not available for this family "
            f"(allowed: {sorted(allowed)})"
        )
    return version, ca_only, soluble


def build_model_id(model_name: str, *, ca_only: bool = False, soluble: bool = False) -> str:
    """Inverse of :func:`parse_model_id` (legacy shim: variant fields -> model_id)."""
    if ca_only and soluble:
        raise ValueError("ca_only + soluble_model is not a valid ProteinMPNN variant")
    if ca_only:
        return f"proteinmpnn_ca_{model_name}"
    if soluble:
        return f"solublempnn_{model_name}"
    return f"proteinmpnn_{model_name}"


def _reject_chains_fixed(obj: "ProteinMPNNScoreInputs | ProteinMPNNGenerateInputs") -> None:
    """Design A: chains/fixed are inferred from X — reject if a request sends them."""
    if obj.chains_to_design is not None or obj.fixed_positions is not None:
        raise ValueError(
            "chains_to_design / fixed_positions must not be passed explicitly; ProteinMPNN "
            "infers designable positions from X-masked residues in the query. Mark designable "
            "positions with X in the input sequence."
        )


def _filtered_from_kwargs(cls, kwargs):
    fields = {f for f in signature(cls).parameters}
    return cls(**{k: v for k, v in kwargs.items() if k in fields})


# Generate-only sampling/conditioning params (and backbone_noise) that don't apply to
# score — score is deterministic (fixed seed=42, no sampling, no backbone noise) over
# the structure's designable positions. #337 assigns rejecting these to the service; we
# also reject them in the worker (the trust-boundary backstop in the validation ladder).
# Detected on the RAW kwargs before FactoryDataclass drops unknown keys; genuinely
# unknown keys are still dropped (forward-compat). n_sequences/start_index are batch
# controls the dispatcher may attach, so they're dropped silently, not rejected.
_SCORE_FORBIDDEN_ARGS = frozenset({
    "temperature", "backbone_noise",
    "omit_aas_global", "omit_aas_per_chain_position",
    "aa_bias_global", "aa_bias_per_position",
    "pssm", "pssm_multi", "pssm_threshold", "pssm_log_odds", "pssm_bias",
    "tie_positions",
})


def _reject_score_only_args(kwargs: dict) -> None:
    bad = sorted(_SCORE_FORBIDDEN_ARGS & set(kwargs))
    if bad:
        raise ValueError(
            f"{bad} are generate-only sampling parameters and do not apply to a score "
            f"request — score is deterministic over the structure's designable positions "
            f"(fixed seed, no sampling, no backbone noise). Remove them."
        )


# Args the dispatcher's REST struct still carries but the worker does NOT support:
# - backbone_noise never functioned in the legacy worker (never forwarded; fixed at 0).
# - probabilities_output_mode (conditional/unconditional/per-position probs) is a
#   distinct operation (probability matrices, not sequence design) that was never wired;
#   if needed it should be its own InferenceMethod, not a generate flag.
# Rejected rather than silently dropped so a REST caller gets a clear signal.
_GENERATE_UNSUPPORTED_ARGS = frozenset({"backbone_noise", "probabilities_output_mode"})


def _reject_generate_unsupported_args(kwargs: dict) -> None:
    bad = sorted(_GENERATE_UNSUPPORTED_ARGS & set(kwargs))
    if bad:
        raise ValueError(
            f"{bad} are not supported by the ProteinMPNN worker — backbone_noise is fixed "
            f"at 0 (deterministic backbone), and probability-output modes are a separate "
            f"operation that is not implemented. Remove them."
        )


@dataclass(kw_only=True)
class ProteinMPNNScoreInputs(FactoryDataclass):
    """Inputs for a ``score`` request.

    Sampling-only args (temperature/omit/bias/pssm/tie) are intentionally NOT fields —
    they can't change the score and are dropped by ``from_kwargs`` (the dispatcher
    rejects them on score). ``seed`` is forced to the score seed in the method; the
    field only records what was sent. ``chains_to_design``/``fixed_positions`` are
    declared solely to reject them (Design A).
    """

    query_path: str
    query_id: Optional[str] = None
    model_id: str = "proteinmpnn"
    sequences: Optional[List[str]] = None
    id: str = ""
    job_id: str = ""
    seed: Optional[int] = None
    chains_to_design: Optional[List[str]] = None
    fixed_positions: Optional[List[List[int]]] = None

    def __post_init__(self) -> None:
        if not self.query_id:
            raise ValueError("score requires query_id (params_id key)")
        if not self.sequences:
            raise ValueError("score requires non-empty sequences")
        _reject_chains_fixed(self)

    @classmethod
    def from_dict(cls, **kwargs) -> "ProteinMPNNScoreInputs":
        _reject_score_only_args(kwargs)  # check raw keys before unknowns are dropped
        return super().from_dict(**kwargs)

    @classmethod
    def from_kwargs(cls, **kwargs) -> "ProteinMPNNScoreInputs":
        _reject_score_only_args(kwargs)
        return _filtered_from_kwargs(cls, kwargs)


@dataclass(kw_only=True)
class ProteinMPNNGenerateInputs(FactoryDataclass):
    """Inputs for a ``generate`` request, including all sampling/conditioning args.

    These generate-only args thread through ``conditioning.py`` into ``native.featurize``
    / ``native.generate``. ``chains_to_design``/``fixed_positions`` are declared solely
    to reject them (Design A).
    """

    query_path: str
    query_id: Optional[str] = None
    model_id: str = "proteinmpnn"
    id: str = ""
    job_id: str = ""
    start_index: int = 0
    n_sequences: int = 1
    temperature: float = 0.1
    seed: Optional[int] = None
    omit_aas_global: Optional[List[str]] = None
    omit_aas_per_chain_position: Optional[Dict[str, List[tuple[List[int], str]]]] = None
    aa_bias_global: Optional[Dict[str, float]] = None
    aa_bias_per_position: Optional[Dict[str, List[List[float]]]] = None
    pssm: Optional[Dict[str, Dict[str, List[float]]]] = None
    pssm_multi: float = 0.0
    pssm_threshold: float = 0.0
    pssm_log_odds: bool = False
    pssm_bias: bool = False
    tie_positions: Optional[List[List[int]]] = None
    chains_to_design: Optional[List[str]] = None
    fixed_positions: Optional[List[List[int]]] = None

    def __post_init__(self) -> None:
        _reject_chains_fixed(self)

    @classmethod
    def from_dict(cls, **kwargs) -> "ProteinMPNNGenerateInputs":
        _reject_generate_unsupported_args(kwargs)  # raw keys before unknowns are dropped
        return super().from_dict(**kwargs)

    @classmethod
    def from_kwargs(cls, **kwargs) -> "ProteinMPNNGenerateInputs":
        _reject_generate_unsupported_args(kwargs)
        return _filtered_from_kwargs(cls, kwargs)
