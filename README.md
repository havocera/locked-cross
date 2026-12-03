# LOCKED-CROSS reproducibility materials

Code and aggregate verification outputs accompanying the manuscript "LOCKED-CROSS: a coverage-aware framework for validating cancer drug-response models across screening platforms."

Author: Zhenyu Wang, Xinyang Normal University.

## Reproduce

Use Python 3.11 or later. Create an isolated environment, install the pinned dependencies with `python -m pip install -r requirements-lock.txt`, and install the package in editable mode with `python -m pip install -e .`.

The original study inputs are third-party resources and are not redistributed here. Obtain the cited CODERData 2.2.1 release and the GDSCv1/NCI60 holdout inputs under their respective source terms, place processed tables under a local `data/` directory as documented in each script's CLI contract, and follow `docs/confirmatory_protocol_v1.md` and `docs/evaluation_framework.md`. Note that `docs/confirmatory_protocol_v1.md` is retained byte-for-byte so that its SHA-256 matches `confirmatory_protocol_sha256` in `results/model_lock.json`; historical pre-lock filenames mentioned inside that frozen document reflect the original development workspace.

Aggregate verification outputs and lock metadata are supplied in:

- `results/model_lock.json`
- `results/holdout_confirmation_seeded/`
- `results/repair_historical_population/`
- `results/repair_holm/`
- `results/repair_scaffold_comparison/`
- `results/repair_descriptor_sensitivity/`

Machine-readable figure source CSVs are provided in `figures_q1/`, and formatted manuscript/supplementary tables are provided in `tables_q1/` (rebuildable via `python scripts/build_supplementary_workbook.py --root .`).

Run implementation and statistical invariant tests with `python tests/run_tests.py`. Optional model and chemistry tests use dependencies listed in `pyproject.toml` (including PyTorch, LightGBM, and RDKit).

## Scope

This repository provides benchmark code and reproducibility materials only. It does not provide clinical recommendations or a universally transferable predictor. Protocol deviations and upstream repository audit notes are documented in `docs/protocol_deviations.md` and `docs/reproducibility_audit.md`.
