# Patterns

- Keep preprocessing validation logic isolated in helper modules for direct unit testing.
- Parse-dependent validation should occur only after `parsed_pdbs.jsonl` is generated.
- Prefer fail-fast validation for user-provided payloads; reserve filtering behavior for auto-derived defaults only when explicitly intended.
