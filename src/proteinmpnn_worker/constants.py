"""Shared ProteinMPNN constants."""

# Canonical ProteinMPNN amino-acid ordering (21 tokens incl. X), as used by the
# vendored model and helper scripts (run-script L64). Index map encodes AA strings
# to model token ids.
ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
ALPHABET_DICT = {aa: i for i, aa in enumerate(ALPHABET)}
