from dataclasses import dataclass, field
from enum import Enum
from inspect import signature
from typing import Dict, List, Literal, Optional, Set

from openprotein import MolecularComplex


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
