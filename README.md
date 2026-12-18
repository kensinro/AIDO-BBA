# AIDO-BBA: modular black-box audit for cancer transcriptomic classification

AIDO-BBA is a reproducible computational audit workflow for separating aggregate discrimination from patient-level cross-model rank disagreement, resampling instability, held-out attribution, biological-process representation completeness, representation gaps, fuzzy explanatory allocation, and evidence-bounded audit follow-up triage.

## Scientific scope

The repository accompanies the manuscript **“A modular computational audit framework for high-dimensional transcriptomic classifiers: patient-level disagreement, explanatory completeness, and representation gaps.”** The primary implementation uses TCGA-BRCA stage classification. METABRIC, GSE96058, and TCGA-KIRC are replacement stress tests. Audit outputs are computational descriptors—not biological subtypes, mechanisms, diagnostic entities, clinical directives, or demonstrated clinical utility.

The 2026-10-04 repair line corrects several manuscript-facing definitions while preserving historical execution provenance. The repaired contract is documented in [`docs/SCIENTIFIC_REPAIR_CONTRACT_2026-10-04.md`](docs/SCIENTIFIC_REPAIR_CONTRACT_2026-10-04.md) and encoded in [`aido_bba/audit_contract.py`](aido_bba/audit_contract.py). In particular:

- primary cross-model disagreement uses calibration-insensitive rank separation `D_rank`, while raw probability separation is descriptive only;
- attribution-mass coverage is the gene-level mapped absolute attribution fraction;
- fuzzy memberships are independent per-axis magnitude memberships and are not constrained to sum to one;
- the historical mutually exclusive integrated patient taxonomy is retired from the repaired primary analysis;
- audit follow-up triage retains four source-verified overlapping computational flags, while the historical `model arbitration` action is superseded;
- repaired statistical-family counts exclude invalid groupings tied to the retired integrated taxonomy or raw-probability model-dependence tier.

## Repository map

```text
AIDO-BBA/
├── aido_bba/                  # configuration, schema validation, demo pipeline, repaired audit contract
├── configs/                   # example local-path configuration
├── scripts/
│   ├── primary_brca/          # primary audit cell sources in execution order
│   ├── recommendation/        # specificity and constrained-null audits
│   └── external/              # METABRIC, GSE96058, and KIRC stress tests
├── demo/                      # deterministic self-contained execution demonstration
├── tests/                     # schema, deterministic, failure-state, and repair-contract tests
├── .github/workflows/         # continuous-integration workflow
├── docs/                      # workflow, data layout, output, and scientific repair contracts
└── legacy/                    # original development files retained for provenance
```

## Installation

```bash
conda env create -f environment.yml
conda activate aido-bba
```

or

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Local configuration

Copy the example file and edit only the local paths:

```bash
copy configs\config.example.json config.local.json
```

Linux/macOS:

```bash
cp configs/config.example.json config.local.json
```

`config.local.json` is excluded from Git because it contains machine-specific paths.

## Recommended execution order

The compact synthetic demonstration below is the recommended first run. For data-authorized reproduction, the primary BRCA analysis is distributed as ordered Python cell sources, not an integrated notebook:

1. Inspect `scripts/primary_brca/` and execute the numbered cell sources in their documented order in a shared Python/IPython working session. They can depend on definitions established by previous cells and on locally generated outputs; do not treat them as independent entry points.
2. After a valid primary run, inspect and run `scripts/recommendation/02_recommendation_specificity_audit.py` and `scripts/recommendation/03_recommendation_null_audit.py`, using the correct local run directory.
3. Evaluate the replacement stress-test sources under `scripts/external/`. These are not frozen-model external validation.

Configure private data paths first. Start from the repository root and set the import path if needed (PowerShell: `$env:PYTHONPATH = (Get-Location).Path`; Bash: `export PYTHONPATH="$PWD"`). See [reproducibility and public-data boundaries](docs/REPRODUCIBILITY.md) for the supported smoke test, the cell-source limitation, and safe output handling. Full cohort reproduction requires the original source data and a separately verified execution environment; no complete cohort replay is asserted by this repository-maintenance update.

## Compact self-contained demonstration

A deterministic synthetic demonstration verifies the executable audit contract without downloading governed molecular datasets:

```bash
python demo/run_demo.py
```

The compact run validates input schemas, expression orientation, patient matching, endpoint parsing, repeated out-of-fold modelling, patient-level reliability outputs, simplified representation accounting, explicit failure logging, and output schemas. Generated files are written to `demo/demo_outputs/`.

The demonstration tests software execution and interface integrity. It does **not** reproduce the manuscript-scale SHAP analysis, biological results, or clinical claims.

## Automated tests and continuous integration

Install the development requirements and run the test suite:

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests cover valid inputs, missing columns, duplicate or unmatched patients, invalid endpoint labels, non-numeric expression values, reversed expression orientation, deterministic output counts and schemas, explicit failure-state artifacts, and the repaired manuscript-facing audit definitions. GitHub Actions runs both the test suite and compact demonstration on pushes and pull requests.

## Data availability

The repository does **not** redistribute TCGA, METABRIC, GSE96058, GO/MSigDB, HGNC, or NCBI Gene files. Obtain data from their original repositories and arrange them as described in [`docs/DATA_LAYOUT.md`](docs/DATA_LAYOUT.md).

## Reproducibility notes

- Feature selection is performed inside training folds.
- Patient-level model outputs are out-of-fold.
- TreeSHAP is computed on held-out samples and checked for exact additivity.
- Process reconstruction retains an explicit unmapped residual.
- Cross-model disagreement in the repaired manuscript is represented primarily by `D_rank`, not a hard raw-probability state.
- Fuzzy explanatory memberships are independent per-axis magnitudes; overlapping high memberships are valid by construction.
- Audit follow-up flags are overlapping computational outputs, not patient-management recommendations.
- External analyses retrain compatible models and are replacement stress tests, not frozen-model validation.
- Local configuration, common private-data directories, and demo/run outputs are excluded by the repository's [ignore rules](.gitignore). These are a safeguard, not a complete confidentiality check; do not commit governed source data or patient-level reports.

## Public maintenance status

The 2026-12-18 maintenance update on `main` improves public documentation, output exclusions, repository metadata, and synthetic regression checks. It leaves the v1.1.0 scientific definitions, software version, release tag and license unchanged. See [CHANGELOG.md](CHANGELOG.md) for the maintenance scope.

## Citation and release status

See [`CITATION.cff`](CITATION.cff) and [`RELEASE_NOTES_v1.1.0.md`](RELEASE_NOTES_v1.1.0.md). Historical [v1.0.1](https://github.com/kensinro/AIDO-BBA/releases/tag/v1.0.1) remains provenance evidence. The repaired scientific-contract [GitHub Release v1.1.0](https://github.com/kensinro/AIDO-BBA/releases/tag/v1.1.0) was published on 2026-10-05; its `v1.1.0` Git tag resolves to commit `7dabd582e80600024e8c19988249541e2a2d4c79`. Repository metadata declares version 1.1.0. **GitHub release/tag verification does not independently verify any Zenodo archival DOI**; archival metadata and its binding to this exact release must be checked separately before a manuscript claims an independently verified archival deposit. The release contract is a software/reproducibility artifact, not independent reproduction of the manuscript-scale biological analyses.

## License

The current repository is provided for personal evaluation under the terms in [`LICENSE`](LICENSE). Do not describe the repository as open source unless and until an approved open-source license replaces the current terms.
