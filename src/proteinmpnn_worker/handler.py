"""ProteinMPNN handler."""

import gc
import json
import re
import subprocess
from enum import Enum
from pathlib import Path
from typing import Any, Iterator

import fsspec
import gemmi
import numpy as np
from modelcore.base import AbstractModel
from openprotein import MolecularComplex

from proteinmpnn_worker import config
from proteinmpnn_worker.indexing import (
    load_parsed_chain_lengths,
    load_parsed_chain_sequences,
    normalize_design_positions,
    normalize_omit_aas_per_chain_position,
    restore_designed_sequence_to_original_length,
    validate_aa_bias_per_position,
    validate_chains_exist,
)
from proteinmpnn_worker.results import GenerateResult, SequenceResult
from proteinmpnn_worker.schemas import ProteinMPNNArgs

from .logger import init_logging

logger = init_logging(config.LOGLEVEL)


class ProteinMPNNHandler(AbstractModel):
    def __init__(
        self,
        model_id: str = "ProteinMPNN",
    ) -> None:
        self.logger = logger
        self.model_id = self.model_name = model_id
        self.logger.info(f"initializing model {model_id}")
        self.dtype = None
        self._initialized = False
        self.fs, self.fs_root = fsspec.core.url_to_fs(config.ARTIFACTS_DIR)
        self.logger.info("ProteinMPNN model initialized")

    def setup(self, device):
        if self._initialized:
            return
        self.device = device
        self._initialized = True

    def _parse_query_model_defaults(
        self, model: MolecularComplex, args: ProteinMPNNArgs
    ) -> None:
        """Parse structure to set default values for args if not already set.

        Uses X-masked residues in the input structure to determine:
        - chains_to_design: chains containing X residues
        - fixed_positions: non-X positions per chain
        - ca_only: whether structure only has CA atoms
        """
        # Track chains with X residues and their fixed positions
        chains_with_x = {}
        has_full_backbone = False

        for chain_id, protein in model.proteins.items():
            x_positions = []
            fixed_positions = []

            # check if is all backbone atoms is nan
            has_full_backbone = not np.all(
                np.isnan(protein.coordinates[:, [0, 1, 2, 4]])
            )
            for i, residue in enumerate(protein.sequence.decode()):
                if residue == "X":
                    x_positions.append(i + 1)
                else:
                    fixed_positions.append(i + 1)

            # Only track chains that have X residues
            if x_positions:
                chains_with_x[chain_id] = fixed_positions

        # Reject inputs that would silently fall through to a full-complex
        # redesign: no X residues to mark designable positions, and the caller
        # didn't explicitly opt into redesigning specific chains.
        if (
            args.output_type == "generate"
            and not chains_with_x
            and args.chains_to_design is None
        ):
            raise ValueError(
                "No designable positions found: input structure has no "
                "X-masked residues and chains_to_design was not provided. "
                "Mark designable positions with X in the input sequence, or "
                "pass chains_to_design explicitly."
            )

        # Set defaults only if not already provided
        if args.chains_to_design is None and chains_with_x:
            args.chains_to_design = list(chains_with_x.keys())
            self.logger.info(
                f"[{args.id}] Auto-detected chains_to_design: {args.chains_to_design}"
            )

        if args.fixed_positions is None and chains_with_x:
            # Order fixed_positions to match chains_to_design
            if args.chains_to_design:
                args.fixed_positions = [
                    chains_with_x.get(chain_id, [])
                    for chain_id in args.chains_to_design
                ]
                self.logger.info(
                    f"[{args.id}] Auto-detected fixed_positions {args.fixed_positions}"
                )

        # TODO: see how well ca_only works vs regular on ca_only structures before auto-detect
        # if args.ca_only is False:  # Only auto-detect if not explicitly set to True
        #     # If we never found full backbone atoms, assume CA-only
        #     if not has_full_backbone:
        #         args.ca_only = True
        #         self.logger.info(f"[{args.id}] Auto-detected ca_only mode")

    def preprocess(self, data: dict[str, Any]) -> tuple[ProteinMPNNArgs, Path]:
        # Get and set up the msas
        args = ProteinMPNNArgs.from_kwargs(**data)
        fixed_positions_provided_by_user = data.get("fixed_positions") is not None
        self.logger.info(f"[{args.id}] Got request for {args.n_sequences}")

        result_dir = Path("results").joinpath(args.id)
        result_dir.mkdir(parents=True, exist_ok=True)

        input_pdbs_folder_path = result_dir / "pdbs"
        input_pdbs_folder_path.mkdir(exist_ok=True)
        input_pdb_file_path = input_pdbs_folder_path / f"{args.job_id}.pdb"
        # if getting from prompt service, replace .npz in query_path
        args.query_path = args.query_path.replace(
            ".npz", ".cif"
        )  # look for cif instead

        # retrieve query (could be CIF or PDB)
        if "://" in args.query_path:
            fs, path = fsspec.core.url_to_fs(args.query_path)
            with fs.open(path) as f:
                query_content = f.read()
        else:
            with self.fs.open(f"{self.fs_root}/{args.query_path}") as f:
                query_content = f.read()

        # if getting from design, replace mmcif with query.cif
        args.query_path = args.query_path.replace(
            "mmcif", "query.cif"
        )  # look for cif instead

        # Read structure (gemmi auto-detects format)
        # Write to temp file first since gemmi needs a file path
        temp_query_path = result_dir / f"temp_query{Path(args.query_path).suffix}"
        temp_query_path.write_bytes(query_content)

        model = MolecularComplex.from_filepath(str(temp_query_path))
        args.query_model = model

        # Convert to PDB format (ProteinMPNN requires PDB)
        # Use minimal options to write only CRYST1 and coordinates
        input_pdb_file_path.write_text(model.make_pdb_string())

        # Clean up temp file
        temp_query_path.unlink()

        # Parse structure to set default values if not provided
        self._parse_query_model_defaults(model, args)

        # run parse to get jsonl - useful for chains_to_design / fixed_positions
        parse_command = [
            "pixi",
            "run",
            "--frozen",
            "python",
            "ProteinMPNN/helper_scripts/parse_multiple_chains.py",
            "--input_path",
            str(input_pdbs_folder_path),
            "--output_path",
            str(result_dir / "parsed_pdbs.jsonl"),
        ]
        if args.ca_only:
            parse_command += ["--ca_only"]
        parse_proc = subprocess.Popen(
            parse_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # You can separate stderr if needed
            text=True,  # Decodes bytes to str automatically
            bufsize=1,  # Line-buffered
        )
        assert parse_proc.stdout is not None
        parse_output_lines: list[str] = []
        for line in parse_proc.stdout:
            line = line.rstrip()
            self.logger.info(f"[{args.id}] {line}")
            parse_output_lines.append(line)
        if parse_proc.wait() != 0:
            raise RuntimeError(self._format_subprocess_failure(parse_output_lines, parse_proc.returncode, "parse_multiple_chains"))

        parsed_chain_lengths = load_parsed_chain_lengths(result_dir / "parsed_pdbs.jsonl")
        self.logger.info(
            f"[{args.id}] Parsed chain lengths from parsed_pdbs.jsonl: {parsed_chain_lengths}"
        )

        if args.chains_to_design:
            validate_chains_exist(args.chains_to_design, parsed_chain_lengths)

        if args.fixed_positions is not None:
            args.fixed_positions, dropped_positions = normalize_design_positions(
                field_name="fixed_positions",
                chains_to_design=args.chains_to_design,
                per_chain_positions=args.fixed_positions,
                chain_lengths=parsed_chain_lengths,
                auto_filter_out_of_range=not fixed_positions_provided_by_user,
            )
            self.logger.info(
                f"[{args.id}] Normalized fixed_positions: {args.fixed_positions}"
            )
            if dropped_positions:
                self.logger.warning(
                    f"[{args.id}] Detected sequence-vs-structure drift; dropped out-of-range auto-fixed positions: {dropped_positions}"
                )

        if args.tie_positions is not None:
            args.tie_positions, _ = normalize_design_positions(
                field_name="tie_positions",
                chains_to_design=args.chains_to_design,
                per_chain_positions=args.tie_positions,
                chain_lengths=parsed_chain_lengths,
                auto_filter_out_of_range=False,
            )
            self.logger.info(
                f"[{args.id}] Normalized tie_positions: {args.tie_positions}"
            )

        if args.omit_aas_per_chain_position:
            args.omit_aas_per_chain_position = normalize_omit_aas_per_chain_position(
                omit_aas_per_chain_position=args.omit_aas_per_chain_position,
                chain_lengths=parsed_chain_lengths,
            )

        if args.aa_bias_per_position:
            validate_aa_bias_per_position(
                aa_bias_per_position=args.aa_bias_per_position,
                chain_lengths=parsed_chain_lengths,
            )

        # run assign_chain
        if args.chains_to_design:
            assign_command = [
                "pixi",
                "run",
                "--frozen",
                "python",
                "ProteinMPNN/helper_scripts/assign_fixed_chains.py",
                "--input_path",
                str(result_dir / "parsed_pdbs.jsonl"),
                "--output_path",
                str(result_dir / "assigned_pdbs.jsonl"),
                "--chain_list",
                " ".join(args.chains_to_design),
            ]
            assign_proc = subprocess.Popen(
                assign_command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert assign_proc.stdout is not None
            assign_output_lines: list[str] = []
            for line in assign_proc.stdout:
                line = line.rstrip()
                self.logger.info(f"[{args.id}] {line}")
                assign_output_lines.append(line)
            if assign_proc.wait() != 0:
                raise RuntimeError(self._format_subprocess_failure(assign_output_lines, assign_proc.returncode, "assign_fixed_chains"))

        # run fix_pos
        if args.fixed_positions:
            if args.chains_to_design is None or len(args.fixed_positions) != len(
                args.chains_to_design
            ):
                raise ValueError(
                    "Expected fixed_positions to have chains_to_design specified and with the same length"
                )
            fix_pos_command = [
                "pixi",
                "run",
                "--frozen",
                "python",
                "ProteinMPNN/helper_scripts/make_fixed_positions_dict.py",
                "--input_path",
                str(result_dir / "parsed_pdbs.jsonl"),
                "--output_path",
                str(result_dir / "fixed_pdbs.jsonl"),
                "--chain_list",
                " ".join(args.chains_to_design),
                "--position_list",
                ",".join(
                    [" ".join([str(p) for p in pos]) for pos in args.fixed_positions]
                ),
            ]
            fix_pos_proc = subprocess.Popen(
                fix_pos_command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,  # You can separate stderr if needed
                text=True,  # Decodes bytes to str automatically
                bufsize=1,  # Line-buffered
            )
            assert fix_pos_proc.stdout is not None
            fix_pos_output_lines: list[str] = []
            for line in fix_pos_proc.stdout:
                line = line.rstrip()
                self.logger.info(f"[{args.id}] {line}")
                fix_pos_output_lines.append(line)
            if fix_pos_proc.wait() != 0:
                raise RuntimeError(self._format_subprocess_failure(fix_pos_output_lines, fix_pos_proc.returncode, "make_fixed_positions_dict"))

        # run tie_pos
        if args.tie_positions:
            if args.chains_to_design is None or len(args.tie_positions) != len(
                args.chains_to_design
            ):
                raise ValueError(
                    "Expected tie_positions to have chains_to_design specified and with the same length"
                )
            tie_pos_command = [
                "pixi",
                "run",
                "--frozen",
                "python",
                "ProteinMPNN/helper_scripts/make_tied_positions_dict.py",
                "--input_path",
                str(result_dir / "parsed_pdbs.jsonl"),
                "--output_path",
                str(result_dir / "tied_pdbs.jsonl"),
                "--chain_list",
                " ".join(args.chains_to_design),
                "--position_list",
                ",".join(
                    [" ".join([str(p) for p in pos]) for pos in args.tie_positions]
                ),
            ]
            tie_pos_proc = subprocess.Popen(
                tie_pos_command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,  # You can separate stderr if needed
                text=True,  # Decodes bytes to str automatically
                bufsize=1,  # Line-buffered
            )
            assert tie_pos_proc.stdout is not None
            tie_pos_output_lines: list[str] = []
            for line in tie_pos_proc.stdout:
                line = line.rstrip()
                self.logger.info(f"[{args.id}] {line}")
                tie_pos_output_lines.append(line)
            if tie_pos_proc.wait() != 0:
                raise RuntimeError(self._format_subprocess_failure(tie_pos_output_lines, tie_pos_proc.returncode, "make_tied_positions_dict"))
        return args, result_dir

    def compute(self, data: tuple[ProteinMPNNArgs, Path]) -> Iterator:
        args, result_dir = data
        pmpnn_command = [
            "pixi",
            "run",
            "--frozen",
            "python",
            "ProteinMPNN/protein_mpnn_run.py",
            "--jsonl_path",
            str(result_dir / "parsed_pdbs.jsonl"),
            "--out_folder",
            str(result_dir),
        ]
        pmpnn_command += [
            "--model_name",
            (
                args.model_name.value
                if isinstance(args.model_name, Enum)
                else args.model_name
            ),
        ]
        if args.ca_only:
            pmpnn_command += ["--ca_only"]
        if args.soluble_model:
            pmpnn_command += ["--use_soluble_model"]
        if args.output_type == "score":
            if args.sequences is None:
                raise ValueError("Expected sequences to score")
            fasta_builder = []
            for i, seq in enumerate(args.sequences):
                fasta_builder.append(f">{i+1}")
                seq = seq.replace(":", "/")
                fasta_builder.append(seq)
            fasta = "\n".join(fasta_builder)
            fasta_filepath = result_dir / "score_sequences.fa"
            fasta_filepath.write_text(fasta)
            pmpnn_command += [
                "--path_to_fasta",
                str(fasta_filepath),
            ]
            pmpnn_command += [
                "--score_only",
                "1",
            ]
        pmpnn_command += ["--num_seq_per_target", str(args.n_sequences)]
        # Flag added by our vendored protein_mpnn_run.py overlay; makes
        # ProteinMPNN emit total log-likelihoods over its actual loss mask
        # instead of mean NLL/L (which would require reverse-engineering
        # the mask in postprocess).
        pmpnn_command += ["--score_as_log_likelihood", "1"]
        pmpnn_command += ["--sampling_temp", str(args.temperature)]
        if args.chains_to_design:
            pmpnn_command += [
                "--chain_id_jsonl",
                str(result_dir / "assigned_pdbs.jsonl"),
            ]
        if args.fixed_positions:
            pmpnn_command += [
                "--fixed_positions_jsonl",
                str(result_dir / "fixed_pdbs.jsonl"),
            ]
        if args.omit_aas_global:
            pmpnn_command += [
                "--omit_AAs",
                "".join(args.omit_aas_global),
            ]
        if args.omit_aas_per_chain_position:
            omit_AA_jsonl = result_dir / "omit_AA.jsonl"
            omit_AA_jsonl.write_text(
                json.dumps({args.job_id: args.omit_aas_per_chain_position})
            )
            pmpnn_command += ["--omit_AA_jsonl", str(omit_AA_jsonl)]
        if args.aa_bias_global:
            bias_AA_jsonl = result_dir / "bias_AA.jsonl"
            bias_AA_jsonl.write_text(json.dumps(args.aa_bias_global))
            pmpnn_command += ["--bias_AA_jsonl", str(bias_AA_jsonl)]
        if args.aa_bias_per_position:
            bias_by_res_jsonl = result_dir / "bias_by_res.jsonl"
            bias_by_res_jsonl.write_text(
                json.dumps({args.job_id: args.aa_bias_per_position})
            )
            pmpnn_command += ["--bias_by_res_jsonl", str(bias_by_res_jsonl)]
        if args.pssm:
            pssm_jsonl = result_dir / "pssm.jsonl"
            pssm_jsonl.write_text(json.dumps({args.job_id: args.pssm}))
            pmpnn_command += ["--pssm_jsonl", str(pssm_jsonl)]
        if args.pssm_multi:
            pmpnn_command += ["--pssm_multi", str(args.pssm_multi)]
        if args.pssm_threshold:
            pmpnn_command += ["--pssm_threshold", str(args.pssm_threshold)]
        if args.pssm_log_odds:
            pmpnn_command += ["--pssm_log_odds_flag", "1"]
        if args.pssm_bias:
            pmpnn_command += ["--pssm_bias_flag", "1"]
        if args.tie_positions:
            pmpnn_command += [
                "--tied_positions_jsonl",
                str(result_dir / "tied_pdbs.jsonl"),
            ]
        if args.seed:
            pmpnn_command += ["--seed", str(args.seed)]
        self.logger.info(
            f"[{args.id}] Running ProteinMPNN with {' '.join(pmpnn_command)}"
        )
        ProteinMPNN_proc = subprocess.Popen(
            pmpnn_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # You can separate stderr if needed
            text=True,  # Decodes bytes to str automatically
            bufsize=1,  # Line-buffered
        )
        assert ProteinMPNN_proc.stdout is not None
        pmpnn_output_lines: list[str] = []
        for line in ProteinMPNN_proc.stdout:
            line = line.rstrip()
            self.logger.info(f"[{args.id}] {line}")
            pmpnn_output_lines.append(line)
        if ProteinMPNN_proc.wait() != 0:
            raise RuntimeError(self._format_subprocess_failure(pmpnn_output_lines, ProteinMPNN_proc.returncode, "ProteinMPNN"))
        # output dir from ProteinMPNN docs
        yield result_dir, args

    @staticmethod
    def _format_subprocess_failure(output_lines: list[str], returncode: int, label: str = "subprocess") -> str:
        # Scan from the end for the last Python traceback block; fall back to the tail of output.
        tb_start: int | None = None
        for idx in range(len(output_lines) - 1, -1, -1):
            if output_lines[idx].lstrip().startswith("Traceback (most recent call last):"):
                tb_start = idx
                break
        if tb_start is not None:
            snippet = "\n".join(output_lines[tb_start:])
            last_line = next(
                (ln for ln in reversed(output_lines[tb_start:]) if ln.strip()),
                "",
            )
            return f"{label} exited with code {returncode}: {last_line}\n{snippet}"
        tail = "\n".join(output_lines[-50:])
        return f"{label} exited with code {returncode}; no traceback found. Last output:\n{tail}"

    def postprocess(self, output: tuple[Path, ProteinMPNNArgs]) -> list:
        result_dir, args = output
        results = []
        if args.output_type == "score":
            assert args.sequences is not None
            for i, sequence in enumerate(args.sequences, start=1):
                npz_filepath = (
                    result_dir / "score_only" / f"{args.job_id}_fasta_{i}.npz"
                )
                # `score` is the total log-likelihood over the loss mask
                # (mask*chain_M*chain_M_pos), produced by ProteinMPNN with
                # --score_as_log_likelihood 1. Larger (closer to zero) is better.
                log_likelihoods = np.load(str(npz_filepath))["score"]
                scores = ",".join(str(ll) for ll in log_likelihoods)
                results.append(
                    SequenceResult(
                        model_id=self.model_id,
                        sequence=sequence,
                        output_type=args.output_type,
                        output=scores,
                        prefix=f"{args.job_id}",  # they differ based on the structure
                    )
                )

        elif args.output_type == "generate":
            fasta_filepath = result_dir / "seqs" / f"{args.job_id}.fa"
            parsed_chain_sequences = load_parsed_chain_sequences(
                result_dir / "parsed_pdbs.jsonl"
            )

            recs = fasta_filepath.read_text().splitlines()
            header = recs[0][1:]
            batch_metadata = {}
            parts = header.split(", ", 1)[1]  # drop the UUID
            d = {}
            for m in re.finditer(r"(\w+)=((?:\[[^\]]*\]|[^,]+))", parts):
                key, val = m.group(1), m.group(2).strip()
                batch_metadata[key] = val
            designed_chain_ids: list[str] = [
                id.strip().strip("'")
                for id in batch_metadata["designed_chains"][1:-1].split(",")
            ]
            recs = recs[2:]
            for i in range(0, len(recs), 2):
                header = recs[i][1:]
                designed_sequence = recs[i + 1]
                designed_sequence = designed_sequence.replace("/", ":")
                designed_sequences: list[str] = designed_sequence.split(":")
                metadata = {
                    k.strip(): v.strip()
                    for k, v in (part.split("=", 1) for part in header.split(","))
                }
                # `score` is the total log-likelihood over the loss mask,
                # produced by ProteinMPNN with --score_as_log_likelihood 1.
                # Larger (closer to zero) is better.
                log_likelihood = float(metadata["score"])
                assert len(designed_chain_ids) == len(designed_sequences)
                assert args.query_model is not None
                designed_proteins = args.query_model.proteins
                for chain_id, seq in zip(designed_chain_ids, designed_sequences):
                    p = designed_proteins[chain_id]
                    original_sequence = p.sequence.decode()
                    if len(seq) != len(original_sequence):
                        if chain_id not in parsed_chain_sequences:
                            raise ValueError(
                                f"Missing parsed sequence for designed chain {chain_id}"
                            )
                        seq = restore_designed_sequence_to_original_length(
                            original_sequence=original_sequence,
                            parsed_sequence=parsed_chain_sequences[chain_id],
                            designed_sequence=seq,
                            chain_id=chain_id,
                        )
                    p.sequence = seq.encode()
                    designed_proteins[chain_id] = p
                # assemble final sequence
                sequence = ":".join(
                    [
                        designed_proteins[chain_id].sequence.decode()
                        for chain_id in sorted(designed_proteins.keys())
                    ]
                )
                results.append(
                    GenerateResult(
                        model_id=self.model_id,
                        sequence=sequence,
                        output=str(log_likelihood),
                        output_type="generate",
                        prefix=f"{args.job_id}/{args.start_index + i//2}",
                    )
                )

        gc.collect()

        # delete the results dir since we don't need the temp files
        # shutil.rmtree(result_dir)

        return results
