"""Index normalization helpers for ProteinMPNN request preprocessing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple


def load_parsed_chain_lengths(parsed_pdbs_jsonl: Path) -> Dict[str, int]:
    """Load chain lengths from parse_multiple_chains output."""
    if not parsed_pdbs_jsonl.exists():
        raise ValueError(f"Missing parsed_pdbs.jsonl: {parsed_pdbs_jsonl}")

    first_record = None
    for raw_line in parsed_pdbs_jsonl.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        first_record = json.loads(line)
        break

    if first_record is None:
        raise ValueError(f"Empty parsed_pdbs.jsonl: {parsed_pdbs_jsonl}")

    chain_lengths: Dict[str, int] = {}
    for key, value in first_record.items():
        if not key.startswith("seq_chain_"):
            continue
        chain_id = key.removeprefix("seq_chain_")
        if not isinstance(value, str):
            raise ValueError(
                f"Invalid parsed sequence for chain {chain_id}: expected string, got {type(value).__name__}"
            )
        chain_lengths[chain_id] = len(value)

    if not chain_lengths:
        raise ValueError(
            f"Unable to infer chain lengths from parsed_pdbs.jsonl: {parsed_pdbs_jsonl}"
        )

    return chain_lengths


def load_parsed_chain_sequences(parsed_pdbs_jsonl: Path) -> Dict[str, str]:
    """Load parsed chain sequences from parse_multiple_chains output."""
    if not parsed_pdbs_jsonl.exists():
        raise ValueError(f"Missing parsed_pdbs.jsonl: {parsed_pdbs_jsonl}")

    first_record = None
    for raw_line in parsed_pdbs_jsonl.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        first_record = json.loads(line)
        break

    if first_record is None:
        raise ValueError(f"Empty parsed_pdbs.jsonl: {parsed_pdbs_jsonl}")

    chain_sequences: Dict[str, str] = {}
    for key, value in first_record.items():
        if not key.startswith("seq_chain_"):
            continue
        chain_id = key.removeprefix("seq_chain_")
        if not isinstance(value, str):
            raise ValueError(
                f"Invalid parsed sequence for chain {chain_id}: expected string, got {type(value).__name__}"
            )
        chain_sequences[chain_id] = value

    if not chain_sequences:
        raise ValueError(
            f"Unable to infer chain sequences from parsed_pdbs.jsonl: {parsed_pdbs_jsonl}"
        )

    return chain_sequences


def _find_wildcard_subsequence(haystack: str, needle: str) -> int | None:
    if len(needle) > len(haystack):
        return None

    for start in range(len(haystack) - len(needle) + 1):
        if all(
            h == n or h == "X" or n == "X"
            for h, n in zip(haystack[start : start + len(needle)], needle)
        ):
            return start
    return None


def restore_designed_sequence_to_original_length(
    *,
    original_sequence: str,
    parsed_sequence: str,
    designed_sequence: str,
    chain_id: str,
) -> str:
    """Reinsert terminal residues dropped by parse to match original length."""
    if len(designed_sequence) == len(original_sequence):
        return designed_sequence
    if len(designed_sequence) != len(parsed_sequence):
        raise ValueError(
            f"Cannot restore chain {chain_id}: designed length {len(designed_sequence)} does not match parsed length {len(parsed_sequence)}"
        )

    start = _find_wildcard_subsequence(original_sequence, parsed_sequence)
    if start is None:
        raise ValueError(
            f"Cannot restore chain {chain_id}: parsed sequence could not be aligned to original sequence"
        )

    end = start + len(parsed_sequence)
    restored = original_sequence[:start] + designed_sequence + original_sequence[end:]
    if len(restored) != len(original_sequence):
        raise ValueError(
            f"Cannot restore chain {chain_id}: restored length {len(restored)} != original length {len(original_sequence)}"
        )
    return restored


def validate_chains_exist(chains: List[str], chain_lengths: Dict[str, int]) -> None:
    missing = [chain_id for chain_id in chains if chain_id not in chain_lengths]
    if missing:
        raise ValueError(
            "Unknown chain(s) in chains_to_design: "
            + ", ".join(missing)
            + f". Parsed chains: {sorted(chain_lengths.keys())}"
        )


def _normalize_positions_for_chain(
    *,
    field_name: str,
    chain_id: str,
    chain_length: int,
    positions: List[int],
    auto_filter_out_of_range: bool,
) -> Tuple[List[int], List[int]]:
    normalized_positions = [int(position) for position in positions]

    out_of_range = [
        position
        for position in normalized_positions
        if position < 1 or position > chain_length
    ]

    if out_of_range:
        if auto_filter_out_of_range:
            kept = [
                position
                for position in normalized_positions
                if 1 <= position <= chain_length
            ]
            return kept, out_of_range
        raise ValueError(
            f"{field_name}: chain={chain_id}, chain_length={chain_length}, out_of_range_positions={out_of_range}"
        )

    return normalized_positions, []


def normalize_design_positions(
    *,
    field_name: str,
    chains_to_design: List[str] | None,
    per_chain_positions: List[List[int]],
    chain_lengths: Dict[str, int],
    auto_filter_out_of_range: bool = False,
) -> Tuple[List[List[int]], Dict[str, List[int]]]:
    if chains_to_design is None:
        raise ValueError(
            f"Expected {field_name} to have chains_to_design specified with matching length"
        )
    if len(per_chain_positions) != len(chains_to_design):
        raise ValueError(
            f"Expected {field_name} length ({len(per_chain_positions)}) to match chains_to_design length ({len(chains_to_design)})"
        )

    validate_chains_exist(chains_to_design, chain_lengths)

    normalized: List[List[int]] = []
    dropped_positions: Dict[str, List[int]] = {}
    for chain_id, positions in zip(chains_to_design, per_chain_positions):
        chain_length = chain_lengths[chain_id]
        normalized_positions, dropped = (
            _normalize_positions_for_chain(
                field_name=field_name,
                chain_id=chain_id,
                chain_length=chain_length,
                positions=positions,
                auto_filter_out_of_range=auto_filter_out_of_range,
            )
        )
        normalized.append(normalized_positions)
        if dropped:
            dropped_positions[chain_id] = dropped

    return normalized, dropped_positions


def normalize_omit_aas_per_chain_position(
    *,
    omit_aas_per_chain_position: Dict[str, List[Tuple[List[int], str]]],
    chain_lengths: Dict[str, int],
) -> Dict[str, List[Tuple[List[int], str]]]:
    normalized_omit: Dict[str, List[Tuple[List[int], str]]] = {}

    for chain_id, entries in omit_aas_per_chain_position.items():
        if chain_id not in chain_lengths:
            raise ValueError(
                f"omit_aas_per_chain_position: unknown chain={chain_id}. Parsed chains: {sorted(chain_lengths.keys())}"
            )
        normalized_entries: List[Tuple[List[int], str]] = []
        for entry in entries:
            if len(entry) != 2:
                raise ValueError(
                    f"omit_aas_per_chain_position: expected [positions, amino_acids], got {entry}"
                )
            positions, amino_acids = entry
            normalized_positions, dropped = (
                _normalize_positions_for_chain(
                    field_name="omit_aas_per_chain_position",
                    chain_id=chain_id,
                    chain_length=chain_lengths[chain_id],
                    positions=list(positions),
                    auto_filter_out_of_range=False,
                )
            )
            if dropped:
                raise ValueError(
                    "omit_aas_per_chain_position: unexpected dropped positions during strict validation"
                )
            normalized_entries.append((normalized_positions, amino_acids))
        normalized_omit[chain_id] = normalized_entries

    return normalized_omit


def validate_aa_bias_per_position(
    *,
    aa_bias_per_position: Dict[str, List[List[float]]],
    chain_lengths: Dict[str, int],
) -> None:
    for chain_id, bias_rows in aa_bias_per_position.items():
        if chain_id not in chain_lengths:
            raise ValueError(
                f"aa_bias_per_position: unknown chain={chain_id}. Parsed chains: {sorted(chain_lengths.keys())}"
            )
        chain_length = chain_lengths[chain_id]
        if len(bias_rows) > chain_length:
            raise ValueError(
                f"aa_bias_per_position: chain={chain_id}, chain_length={chain_length}, received_rows={len(bias_rows)}"
            )
