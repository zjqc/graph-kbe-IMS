# Reproduction package — Graph-KBE screening for simulation-based IMS capacity design

This package accompanies the IISE Transactions manuscript *Configuration design for island manufacturing systems via model-guided candidate screening strategy and evidence-based evaluation*. It contains the simulation and learning code, frozen experiment protocols, authenticated result artifacts, trained model weights, validation predictions, figure data, and follow-up experiment evidence needed to verify the numerical claims reported in the final manuscript.

The package is organized so that the reported numbers can be checked without re-running simulation. Full simulation and training re-runs are also documented, but the multi-GB path banks are regenerated rather than redistributed.

## Quick start

```bash
pip install -r requirements.txt

# Verify the original manuscript evidence chain (106 machine checks)
python scripts/verify_paper_results.py

# Verify the follow-up experiments in the final manuscript (58 machine checks)
python scripts/verify_followup_results.py

# Audit the release package for coverage and hygiene
python scripts/check_release_package.py

# Rebuild all code-generated manuscript figures
python scripts/figures/build_all_figures.py

# Inspect the trained Graph-KBE ensemble and validation predictions
python scripts/inspect_model.py
```

Both verification scripts exit non-zero if any machine assertion fails. They read only bundled artifacts and do not perform simulation.

## What is included

| Component | Location | Purpose |
|---|---|---|
| Simulation and learning source | `src/` | PH-CTMC/DES simulation, Graph-KBE training, candidate screening, paired evaluation, and case-specific experiment runners |
| Frozen protocols and designs | `configs/` | Preregistered configurations for the three main experiments and the follow-up sensitivity, transfer, refit, and release-load analyses |
| Main evidence | `artifacts/results/current/` | Authenticated result namespaces for the original three experiments |
| Trained ensemble and validation evidence | `artifacts/runs/main/full_state_graph_kbe/` | Selected model weights, model-selection reports, validation predictions, seed manifests, and bank SHA-256 manifests |
| Follow-up evidence | `artifacts/runs/iise_revision/` | Curated machine-checkable outputs for training-size sensitivity, capacity/topology transfer, warm-start refitting, budgeted comparisons, throughput, timing, and release-load boundary analyses |
| Figure builders | `scripts/figures/` and `scripts/iise_revision_figures.py` | Rebuild the code-generated manuscript and supplement figures |
| Verification utilities | `scripts/verify_paper_results.py`, `scripts/verify_followup_results.py`, `scripts/inspect_model.py` | Recompute or machine-check quoted statistics from bundled evidence |
| Package manifests | `manifests/` | SHA-256 inventory of package files |

## Follow-up experiment evidence map

| Final manuscript result | Bundled evidence | Analysis/figure code |
|---|---|---|
| Table 7 and Figure S5: training path sensitivity | `artifacts/runs/iise_revision/iise-20261128-dense-gate-07b31e/collected/evidence/` | `scripts/iise_revision_sensitivity.py`, `scripts/iise_revision_sensitivity_screen.py`, `scripts/iise_revision_figures.py` |
| Figure 6 and transfer tables: large capacity deviations and unseen layouts | `artifacts/runs/iise_revision/iise-20261125-xfer-c6c72177/collected/evidence/proposals/`; `artifacts/runs/iise_revision/iise-20261125-des-3ace99/collected/evidence/` | `scripts/iise_revision_transfer.py`, `scripts/iise_revision_audit_transfer.py`, `scripts/iise_revision_figures.py` |
| Figure 7 and refit tables: warm-start versus from-scratch training | `artifacts/runs/iise_revision/iise-20261126-e1-audit-fb603d/collected/evidence/` | `scripts/iise_revision_refit.py`, `scripts/iise_revision_followup_tex.py`, `scripts/iise_revision_figures.py` |
| Budgeted transfer comparison, paired throughput, and wall-clock measurements | `artifacts/runs/iise_revision/iise-20261126-e2-e5-94ad12/collected/evidence/` | `scripts/iise_revision_followup.py`, `scripts/iise_revision_followup_tex.py` |
| Figure S6 and release-load service boundary | `artifacts/runs/iise_revision/iise-20261128-load-boundary-e14bba/collected/evidence/` | `scripts/iise_revision_load_boundary.py`, `scripts/iise_revision_figures.py` |

The curated follow-up evidence excludes duplicated smoke runs, uploaded workspace copies, raw proposal path banks, and large raw replication arrays. It retains the frozen rankings, audit certificates, machine-checkable summaries, per-context/per-action tables, output manifests, and logs needed to regenerate the manuscript tables and figures. The full raw simulation outputs can be regenerated from the frozen configurations and seeds.

## Curation policy

Only files required for the final manuscript's code, data, figure, or immutable evidence chain are retained. Internal working notes, hidden version-control history, caches, smoke duplicates, unrelated legacy showcases, and superseded figure-rendering entry points are excluded. The round-numbered Experiment-1 protocols and evidence directories that remain are not decorative history: the final frozen protocol certifies their exact SHA-256 bytes, so removing or editing them would break the audited evidence chain. They are retained solely as immutable scientific lineage dependencies. Pre-built `figures/generated/` outputs are treated as regenerable products rather than version-controlled evidence; rebuild them with `python scripts/figures/build_all_figures.py`.

## What is not redistributed

- The raw development and validation path banks (about 19 GB in total). Their seed and file manifests are bundled; regenerate them with `src/full_state_graph_bank_runner.py` as documented in `REPRODUCTION.md`.
- Manuscript PDFs and submission documents. This package is the code/data companion.
- Large raw replication arrays whose published statistics are already materialized in the authenticated CSV/JSON evidence. The full generation commands remain available for independent re-execution.

## Python version note

Python 3.11 or newer works directly. On Python 3.10, place `runtime/` on `PYTHONPATH` so that the included `sitecustomize.py` supplies `datetime.UTC`.

## Integrity

`manifests/package_sha256.json` inventories version-controlled package files by SHA-256. The manifest excludes itself and regenerable `figures/generated/` outputs. The verification scripts provide machine assertions for the quoted numerical results; they are the quickest integrity check after copying or unpacking this package.
