# Evidence map: manuscript claims → bundled artifacts

Every number in the manuscript is produced from a **frozen** protocol
(protocol + config + source hash committed *before* the run) followed by an
authenticated artifact written under `artifacts/results/current/` or the
run tree `artifacts/runs/main/full_state_graph_kbe/`. This file maps each
reported result to its artifact.

`ART` below abbreviates `artifacts/results/current/` and `RUN` abbreviates
`artifacts/runs/main/full_state_graph_kbe/`.

## Baseline model validation

| Claim | Artifact |
|---|---|
| Graph-KBE validation Brier = 0.131143 | `RUN/validation/one_look/validation_evaluation.json` → `graph_kbe_metrics.brier` |
| Projected-ridge Brier = 0.127049 | recomputed from `validation_predictions.npz` (`projected_predictions`, `outcomes`) |
| Paired contrast = −0.004094, one-sided LCB = −0.005546 | `validation_evaluation.json` → `projected_minus_graph_kbe.{estimate,ci_lower}` |
| 7,900 validation paths / 94,800 rows, exactly one look | `validation_evaluation.json`, `validation_look_ledger.json` |
| Selected candidate G2_KBE_1, 44 final epochs | `RUN/development/model_selection/selection_report.json` |
| Trained weights | `RUN/development/model_selection/selected_ensemble/member_0{0,1,2}.weights.pt` + `ensemble_manifest.json` |

## Case 1 — eight-context action ranking (oracle-diversity chain, round 5)

Namespace `ART/oracle_diversity_round5/` (earlier development rounds under
`ART/oracle_diversity{,_round2,_round3,_round4}/`):

| Claim | Artifact |
|---|---|
| Eight analysis contexts, 1,024 paired reps/cell | `context_freeze/`, `confirmation/truth/command_manifest.json` |
| Table 6: per-context paired uplift + 95% bootstrap intervals | `confirmation/analysis/descriptive_intervals.json` (`contrasts[]`) |
| Best machine action `g_machine_plus_1`, best transport `agv_plus_1` | `confirmation/proposal/proposal_artifact.json`, `truth/matrix_summary.json` |
| Table 7 + method-comparison figure (6 deterministic methods) | `confirmation/analysis/method_evaluation.json` → `evaluation.methods` |
| 1,000 seeded random rankings (NDCG median 0.212, 5–95% 0.094–0.378) | `method_evaluation.json` → `seeded_random_distribution` |
| Confirmation status (0 extra sims, replacement authorized) | `confirmation/analysis/confirmation_analysis.json` |
| Publication figures rendered by the project | `publication/` |

## Case 2 — budgeted scaling to 52 actions (replication bundle)

Namespace `ART/budgeted_action_ranking/`:

| Claim | Artifact |
|---|---|
| Budget→action-count mapping (0.5→14, 1.0→18, 1.5→44, 2.0→47, 2.5→52) | `replication_publication_bundle/replication_metrics_by_budget_method.csv` |
| Original confirmation outcome (strict Recall@10 = 0.740, negative result) | `replication_publication_bundle/replication_verdict.json` → `original_*` |
| Replication metrics (NDCG@10 = 0.9331, practical coverage 0.995, regret 0.00347) | `replication_verdict.json` → `replication_primary_macro_metrics` |
| Per-budget/per-context metrics | `replication_metrics_by_{budget,context_budget}_method.csv` |
| Protocol/method freezes | `protocol_freeze/`, `original_method_freeze/`, `seed_replication_freeze/` |
| Prospective-design timing 21.8 vs 55.3 min (2.53×) | `ART/prospective_design/prospective_analysis/prospective_analysis.json` → `runtime` |

## Case 3 — bidirectional right-sizing (two rounds)

Namespace `ART/bidirectional_rightsizing_round4/`:

| Claim | Artifact |
|---|---|
| Decision path `agv_minus_1 → no_action` in both validations | `case_gate.json` (`expected_decision_path`, `replicate_paths`) |
| 2,048 paired reps per action/round/validation | `validation_results.json` → `precision_diagnostics.n_pairs` |
| AGV−1 round-1 success 2025/2048 = 0.9888 / 2018/2048 = 0.9854 | `validation_results.json` → `replicates[].rounds[0].action_metrics[agv_minus_1]` |
| Reliability LCBs 0.9798 / 0.9754 (round 1), 0.3562 / 0.3419 (round 2 G−1 etc.) | `replicates[].rounds[].actions[].candidate_reliability_lcb` |
| Signed Graph-KBE screening scores | `validation_results.json` → `replicates[].rounds[].graph_kbe_screening` |
| Protocol/source freeze | `protocol_freeze.json` (freeze id `5ec9ba30…16ef81`, per-source-file SHA-256) |

## Convergence figure (diagnostic, plotting-only)

`diagnostics/graph_kbe_history_retrain/` contains an isolated re-train of the
three candidate architectures (3 seeds each) on the development bank that was
run **only** to produce epoch/step histories for the convergence figure. It is
not model-selection evidence; official selection lives in
`RUN/development/model_selection/`.

## Verifying

```bash
python scripts/verify_paper_results.py   # all checks above, machine-asserted
python scripts/figures/build_all_figures.py   # rebuilds figures/
```

## Full re-run recipe (requires external banks)


The round-numbered oracle-diversity files in the recipe are immutable lineage dependencies of the final frozen Experiment-1 protocol. They are retained only because the final protocol certifies their exact hashes; unrelated working notes, caches, smoke duplicates, and legacy showcase artifacts are not part of this package.

Every runner is staged and fail-closed: it verifies its frozen protocol,
writes into `artifacts/results/current/<namespace>/` or
`artifacts/runs/`, and refuses to overwrite frozen stages. All
protocol/config files named below ship under `configs/`;
`python -m src.<module> --help` prints each runner's full flag surface.

1. Regenerate path banks (or request them) — run the phases in order:

   ```bash
   python -m src.full_state_graph_bank_runner --phase pilot
   python -m src.full_state_graph_bank_runner --phase select-pilot
   python -m src.full_state_graph_bank_runner --phase development --output-dir <bank_dir>
   python -m src.full_state_graph_bank_runner --phase validation  --output-dir <bank_dir>
   ```

   `--protocol` defaults to
   `configs/full_state_graph_kbe_preregistration.json`; the bank
   manifests under `RUN/{development,validation}/bank_*/` define seeds
   and expected SHA-256s. `--print-validation-output` audits an existing
   bank without regenerating it.

2. Train/select the Graph-KBE ensemble on the regenerated bank (one CUDA
   GPU recommended; the recorded run used one):

   ```bash
   python -m src.full_state_graph_runner --mode materialize-development \
       --raw-run-dir <bank_dir> --dataset-dir <ds_dir> --output-dir <out>
   python -m src.full_state_graph_runner --mode development-selection ...
   python -m src.full_state_graph_runner --mode frozen-validation-one-look ...
   ```

   (`--mode` choices: `materialize-development`, `development-selection`,
   `exact-oracle-audit`, `validation-hash-preflight`,
   `frozen-validation-one-look`, `independent-no-fit-verifier`,
   `post-gate5-no-fit-diagnostic`.)

3. Case 1 — oracle-diversity chain (`configs/oracle_diversity*.json`):

   ```bash
   python -m src.oracle_diversity_runner --stage <stage_id> --repo-root . \
       --protocol configs/oracle_diversity.json --runtime-root <rt> \
       --results-root <res>
   python -m src.oracle_diversity_round{2,3}_runner --stage <stage_id> --repo-root .
   python -m src.oracle_diversity_round4_runner  --stage <stage_id> --repo-root .
   python -m src.oracle_diversity_round5_runner  --stage <stage_id> --repo-root . \
       --development-model-dir <models> --device cuda
   python -m src.production_design_runner --config \
       configs/production_design_law_mapping.json --stage <stage_id>
   ```

4. Case 2 — budgeted 52-action scaling + prospective timing:

   ```bash
   python -m src.budgeted_action_ranking_runner <pilot|proposal|\
       rerank-development|reevaluate-development|\
       freeze-confirmation-method|truth> --protocol <cfg> ...
   python -m src.budgeted_action_ranking_replication_runner \
       <freeze-proposal|truth> ...
   python -m src.prospective_design_runner --repo-root . --protocol \
       configs/prospective_design.json --freeze <f> --runtime-root <rt> \
       --tracked-output <t> --development-model-dir <m> \
       --proposal-results <p> --tracked-root <tr>
   ```

5. Case 3 — bidirectional right-sizing; each round runner takes the
   `freeze` then `run` subcommands:

   ```bash
   python -m src.bidirectional_rightsizing_round4 freeze \
       --protocol configs/bidirectional_rightsizing_round4.json \
       --output <freeze.json>
   python -m src.bidirectional_rightsizing_round4 run \
       --protocol <p> --freeze <freeze.json> --output <o> \
       --evidence-output <e>
   ```

   Same `freeze`/`run` pair applies to `src.bidirectional_rightsizing`
   (protocol `configs/bidirectional_rightsizing.json`) and
   `src.bidirectional_rightsizing_round3`
   (`configs/bidirectional_rightsizing_round3.json`).

## Final-manuscript follow-up experiments

The following evidence was added after the original submission and is part of the final manuscript reproduction chain. The quick machine audit is:

```bash
python scripts/verify_followup_results.py
python -B scripts/iise_revision_figures.py --output figures/generated
```

| Result | Evidence root | Machine-checkable outputs |
|---|---|---|
| Training-size sensitivity (400, 500, 600, 700, 800, 1,600 paths) | `artifacts/runs/iise_revision/iise-20261128-dense-gate-07b31e/collected/evidence/` | `audit/sensitivity_summary.csv`, `validation/validation_summary.json`, `case1_sensitivity/` |
| Transfer screening and paired DES (six scenarios, two batches) | `artifacts/runs/iise_revision/iise-20261125-xfer-c6c72177/collected/evidence/proposals/` and `artifacts/runs/iise_revision/iise-20261125-des-3ace99/collected/evidence/` | `proposal_freeze.json`, `audit/des_actions.csv`, `audit/rankings.csv`, `audit/simultaneous_intervals.csv`, `truth/transfer_summary.json` |
| Warm-start and from-scratch refitting on new layouts | `artifacts/runs/iise_revision/iise-20261126-e1-audit-fb603d/collected/evidence/analysis/` | `e1_summary.csv`, `e1_by_batch.csv`, `e1_training_time.csv`, `audit.json` |
| Unit-budget comparison, cost-adjusted comparison, throughput, and timing | `artifacts/runs/iise_revision/iise-20261126-e2-e5-94ad12/collected/evidence/analysis/` | `e2_summary.csv`, `e2_by_batch.csv`, `e4_throughput.csv`, `e5_wall_time_summary.csv` |
| Release-load boundary, 30–40 parts | `artifacts/runs/iise_revision/iise-20261128-load-boundary-e14bba/collected/evidence/` | `boundary/load_grid.csv`, `boundary/screening_by_load.csv`, `boundary/success_by_action.csv`, `boundary/throughput_by_action.csv`, `boundary/boundary_summary.json` |

For redistribution size, raw proposal banks and raw paired-replication arrays are not duplicated in the public package. The bundled rankings, audit certificates, and summary tables are sufficient for figure/table verification. Full re-execution uses the same scripts with the frozen design JSON files under `configs/`; the heavy stages are multi-hour CPU/GPU jobs and should be run with explicit output directories, worker counts, seeds, and hash logging.
