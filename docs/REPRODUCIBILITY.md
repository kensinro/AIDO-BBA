# Public reproducibility guide — AIDO-BBA v1.1.0

## Supported public smoke test

Use an isolated Python environment. Install the existing development dependencies, run the regression suite and run the public synthetic demo from the repository root:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python demo/run_demo.py
```

The demo uses tracked synthetic input tables in `demo/`. Review its generated outputs under `demo/demo_outputs/`, not source-controlled. It tests interface and execution properties, not the biological, patient-level or clinical validity of manuscript-scale results.

## Cohort workflow source

The sequential Python sources under `scripts/primary_brca/` correspond to the primary analysis cells. They are not an independently runnable notebook bundle or a fully exercised standalone CLI pipeline. Read the numbered sources and preserve the shared working-session state and the actual run directory. Do not execute individual downstream cells before their prerequisites. Set `config.local.json` and the actual primary run directory; inspect locally generated manifest/outputs before moving to recommendation and external replacement stress-test scripts. Obtain authorized input data yourself; use the layout in [DATA_LAYOUT.md](DATA_LAYOUT.md). Run in an isolated environment and record versions, seeds, and run identifiers. The public release does not redistribute governed molecular datasets.

The repaired primary definitions are documented in [SCIENTIFIC_REPAIR_CONTRACT_2026-10-04.md](SCIENTIFIC_REPAIR_CONTRACT_2026-10-04.md) and encoded in `aido_bba/audit_contract.py`. Historical `legacy/` and cell sources may contain historical terminology and behavior; do not silently equate them with the repaired contract. Check an output against the relevant definition and provenance before use.

## Data and publication boundary

Keep real patient-level inputs, model output, local configuration, logs, credentials, draft manuscripts, and restricted evidence outside Git. The ignore rules are a practical first layer for common paths but do not remove tracked files or prevent intentional force-adds. Review `git status` and staged file names/content before each commit. Never rely on ignore rules alone for disclosure control.

Public materials here are for personal evaluation subject to [LICENSE](../LICENSE). They establish software and audit-contract scope, not causal inference, patient management, clinical deployment, or publication acceptance.

## Version stability

The GitHub v1.1.0 release and historical tag remain unchanged. The maintenance changes on `main` only clarify the currently published workflow and strengthen synthetic guardrails. No new scientific experiment, analysis result, manuscript or archival DOI is asserted.
