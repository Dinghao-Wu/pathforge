<p align="center">
  <h1 align="center">⚒️ PathForge</h1>
  <p align="center">
    <strong>Automated NEB endpoint preparation for crystal phase transformations</strong>
  </p>
  <p align="center">
    <a href="#quick-start">Quick Start</a> •
    <a href="#features">Features</a> •
    <a href="#how-it-works">How It Works</a> •
    <a href="#reaction-mode">Reaction Mode</a> •
    <a href="#api-reference">API</a> •
    <a href="#citation">Citation</a>
  </p>
</p>

---

PathForge takes two crystal structures (initial and final) and automatically generates NEB-ready intermediate images — handling atom matching, path interpolation, and even composition-changing reactions.

<p align="center">
  <img src="docs/images/pipeline_overview.png" alt="PathForge Pipeline Overview" width="800"/>
</p>

## Capability Matrix

| Feature | Status | Description |
|---|---|---|
| Fixed-composition NEB paths | ✅ **Stable** | Same-composition A→B with Hungarian atom matching |
| Reaction-mode NEB paths | 🧪 **Experimental** | Insertion-dominated reactions (e.g. Cu₆Sn₅ → Cu₃Sn) |
| MatterSim ML validation | 🧪 **Experimental** | Pre-VASP sanity check with ML potentials |
| POSCAR / CIF input | ✅ **Stable** | Read and write VASP-format structures |
| Multiple mapping candidates | ✅ **Stable** | Top-K ranked atom correspondences |
| Collision-aware smoothing | ✅ **Stable** | Repulsive relaxation for overlapping paths |
| Supercell search | ❌ Not yet | Planned for future versions |
| Deletion/removal reactions | ❌ Not yet | Only insertion-dominated closure supported |

## Quick Start

### Install

```bash
pip install -e .
```

**Requirements:** Python ≥ 3.9, NumPy ≥ 1.20, SciPy ≥ 1.6

### Run the built-in demo

```bash
pathforge demo --output demo_run
```

### Generate NEB paths from your own structures

```bash
pathforge generate initial.vasp final.vasp --images 7 --top-k 5 --output my_run
```

### Inspect a structure file

```bash
pathforge info my_structure.cif
```

## Features

### 🔬 Fixed-Composition Mode

For same-composition transformations (e.g. phase transitions, polymorphic changes):

```bash
pathforge generate phase_A.vasp phase_B.vasp --images 7 --top-k 3 --output run01
```

**What happens:**
1. Reads both endpoint structures (POSCAR or CIF)
2. Finds top-K atom correspondences via Hungarian algorithm
3. Generates interpolated NEB images (linear or repulsive-smoothed)
4. Scores and ranks candidates
5. Exports NEB-ready POSCAR files

### ⚗️ Reaction Mode

For composition-changing solid-state reactions where atoms enter from a reservoir:

```bash
pathforge generate Cu6Sn5.vasp Cu3Sn.vasp \
    --reaction --reservoir Cu:source \
    --preset cu-sn --output reaction_run
```

**Example:** Cu₆Sn₅ + 9Cu → 5Cu₃Sn (Sn conserved, Cu from external reservoir)

### 🔍 MatterSim Validation (Optional)

Pre-screen NEB endpoints with ML potentials before expensive DFT:

```bash
pathforge validate-mattersim reaction_run/
```

Requires: `pip install mattersim ase`

## How It Works

### Architecture

```
pathforge/
├── structure.py          # Crystal structure data model
├── poscar.py             # POSCAR read/write
├── cif_reader.py         # Minimal CIF parser
├── lattice.py            # Lattice compatibility checks
├── mapping.py            # Hungarian atom matching (core)
├── pathway.py            # Path generation + interpolation
├── scoring.py            # Candidate ranking
├── visualize.py          # Displacement plots
├── reaction_balance.py   # Composition balancing
├── reaction.py           # Reaction mode orchestrator
├── reaction_closure.py   # Local closure solver (3000 lines)
├── reaction_sites.py     # Insertion site inference
├── reaction_quality.py   # Quality metrics + NEB recommendation
├── reaction_export.py    # NEB/validation export
├── mattersim_validate.py # ML-potential validation
└── cli.py                # Command-line interface
```

### Fixed Mode Pipeline

```mermaid
graph LR
    A["Structure A<br/>(POSCAR/CIF)"] --> M["Atom Matching<br/>Hungarian + Shifts"]
    B["Structure B<br/>(POSCAR/CIF)"] --> M
    M --> I["Interpolation<br/>Linear / Repulsive"]
    I --> S["Scoring<br/>Displacement + Collision"]
    S --> E["Export<br/>NEB POSCAR Images"]
```

### Reaction Mode Pipeline

<p align="center">
  <img src="docs/images/reaction_flow.png" alt="Reaction Mode Pipeline" width="600"/>
</p>

The reaction pipeline solves a 6-step problem:

| Step | Module | What it does |
|---|---|---|
| 1. **Balance** | `reaction_balance.py` | Solve integer stoichiometry: `n₁·A + Δ → n₂·B` |
| 2. **Working Pair** | `reaction_closure.py` | Scale cells to equal total chemistry |
| 3. **Alignment** | `reaction_closure.py` | Find best anchor-species superposition |
| 4. **Local Closure** | `reaction_closure.py` | Insert reservoir atoms, detect/repair overlaps |
| 5. **Handoff** | `reaction.py` | Generate equal-atom NEB endpoints |
| 6. **Export** | `reaction_export.py` | POSCAR images + quality reports + VASP templates |

### Scoring Formula

Each candidate path is ranked by:

```
score = w₁ · max_displacement + w₂ · bond_changes + w₃ · displacement_std + w₄ · collision_penalty
```

Default weights: `w₁=1.0, w₂=0.3, w₃=0.2, w₄=10.0`

## Output Structure

```
my_run/
├── candidate_paths/
│   ├── mapping_001/
│   │   ├── 00/POSCAR          # Image 0 (initial)
│   │   ├── 01/POSCAR          # Image 1
│   │   ├── ...
│   │   ├── 06/POSCAR          # Image 6 (final)
│   │   └── metrics.json       # Path quality metrics
│   └── mapping_002/
│       └── ...
├── reports/
│   └── path_rankings.json     # Ranked candidates
├── summary.txt                # Human-readable summary
├── summary.html               # HTML report
├── displacement_vectors.png   # Atom displacement visualization
└── displacement_profile.png   # Per-image displacement profile
```

For reaction mode, additional outputs:

```
reaction_run/
├── segments/                  # NEB segments per closure candidate
├── recommended_neb/           # Top-ranked NEB-ready segments
├── validation/                # Self-contained VASP validation packages
├── states/                    # Materialized intermediate structures
├── reports/
│   ├── closure_quality.json
│   └── neb_recommendations.json
├── reaction_summary.json
└── summary.txt
```

## CLI Reference

```bash
# Core commands
pathforge demo --output DIR              # Run built-in demo
pathforge generate A.vasp B.vasp [opts]  # Generate NEB paths
pathforge info FILE                      # Inspect a structure
pathforge write-demo --output DIR        # Write demo input files
pathforge validate-mattersim DIR         # ML validation (optional)

# Key options for 'generate'
--images N              # Number of NEB images (default: 7)
--top-k K               # Number of mapping candidates (default: 5)
--interpolation MODE    # 'linear' or 'repulsive' (default: linear)
--reaction              # Enable reaction mode
--reservoir SPEC:ROLE   # e.g. 'Cu:source', 'O:sink'
--preset NAME           # Named config preset (e.g. 'cu-sn')
--no-plots              # Skip PNG output
--verbose / --quiet     # Control output verbosity
--config FILE           # Load settings from YAML
```

## Configuration

Create a YAML config file:

```yaml
top_k: 3
weights:
  w1: 1.0
  w2: 0.3
  w3: 0.2
  w4: 10.0
nn_cutoff: 3.0
collision_cutoff: 0.8
```

```bash
pathforge --config my_config.yaml generate A.vasp B.vasp --output run
```

## Run Tests

```bash
pip install pytest
pytest tests/ -v
```

Current test coverage: **28 tests** across smoke, reaction, and MatterSim modules.

## Roadmap

- [ ] Supercell search for non-commensurate endpoint pairs
- [ ] Removal-to-reservoir (deletion) reaction support
- [ ] True IDPP (Image Dependent Pair Potential) interpolation
- [ ] Performance optimization for large systems (>100 atoms)
- [ ] Additional ML potential backends (MACE, CHGNet)
- [ ] CI/CD with GitHub Actions

## Citation

If you use PathForge in your research, please cite:

```bibtex
@software{pathforge2026,
  title  = {PathForge: Automated NEB Endpoint Preparation for Crystal Phase Transformations},
  author = {PathForge Contributors},
  year   = {2026},
  url    = {https://github.com/YOUR_USERNAME/pathforge}
}
```

## License

[MIT License](LICENSE) — free for academic and commercial use.
