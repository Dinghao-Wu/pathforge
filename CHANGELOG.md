# Changelog

## v0.3.0 (2026-04-07)

### Breaking Changes
- Renamed `apply_idpp_relaxation()` → `apply_repulsive_relaxation()` (honest naming — not a true IDPP implementation)
- Renamed metric `coordination_std` → `displacement_std` (was actually displacement standard deviation, not coordination)
- CLI `--interpolation` now accepts `repulsive` (recommended) and `idpp` (kept as backwards-compatible alias)

### Bug Fixes
- `Structure.reorder()` now validates permutation uniqueness (previously allowed duplicate indices)

### Improvements
- Added comprehensive `.gitignore` for clean repository state
- Added MIT LICENSE
- Rewrote README with architecture diagrams, capability matrix, and honest feature status
- Removed stale `setup.py` (use `pyproject.toml` instead)

## v0.2.0

- Added top-K atom mapping generation and `candidate_paths/mapping_XXX/` outputs.
- Added per-mapping `metrics.json` with displacement, bond-change, and collision metrics.
- Added composite scoring, `reports/path_rankings.json`, and recommended mapping selection.
- Added lattice compatibility checks and clear reaction-type atom-count mismatch errors.
- Replaced the old summary with structured `summary.txt` and `summary.html`.
- Added CIF input support and automatic structure-format detection.
- Added collision-aware interpolation.
- Added displacement visualizations as PNG outputs.
- Added CLI improvements: `info`, `--config`, `--verbose`, `--quiet`, and clearer errors.
- Expanded the test suite with smoke, metrics, ranking, lattice, CIF, CLI, and visualization coverage.

## v0.1.0

- Initial MVP with linear interpolation, single best mapping, and POSCAR export.
