"""Compare the sensitivity checkpoints on the eight frozen Experiment 1 contexts."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np


def predict_paths(state_bank, actions, models, device):
    import torch

    from src.full_state_graph_model import batch_full_state_graphs

    if any(model.training for model in models.values()):
        raise ValueError("Frozen screening checkpoints must have dropout disabled")
    rows = state_bank["rows"]
    path_ids = np.asarray([int(row["path_id"]) for row in rows], dtype=np.int64)
    ids, indices, counts = np.unique(path_ids, return_inverse=True, return_counts=True)
    if not np.all(counts == 12):
        raise ValueError("Experiment 1 proposal scorer requires 12 aligned rows per path")
    scores = np.empty((len(actions), len(models), len(ids)), dtype=np.float64)
    for action_index, action in enumerate(actions):
        action_id = action["action_id"]
        entries = [row["action_states"][action_id] for row in rows]
        if not all(entry["exact_successor_valid"] for entry in entries):
            raise ValueError(f"Invalid exact action closure: {action_id}")
        states = [entry["state"] for entry in entries]
        predictions = np.empty((len(models), len(rows)), dtype=np.float64)
        with torch.no_grad():
            for start in range(0, len(states), 128):
                batch_states = states[start:start + 128]
                batch = batch_full_state_graphs(batch_states, device=device)
                t = torch.as_tensor([row.state_t for row in batch_states], dtype=torch.float64, device=device)
                for model_index, model in enumerate(models.values()):
                    predictions[model_index, start:start + len(batch_states)] = model(batch, t).cpu().numpy()
        scores[action_index] = [np.bincount(indices, weights=predicted) / counts for predicted in predictions]
    no_action = next(i for i, action in enumerate(actions) if action["action_id"] == "no_action")
    if not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
        raise ValueError("Sensitivity checkpoint predictions must be probabilities")
    return ids, scores - scores[no_action][None, :, :]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "fit-protocol", "case-protocol", "published", "published-proposals", "frozen-truth", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fits", type=Path, action="append")
    parser.add_argument("--published-full-control", action="store_true")
    parser.add_argument("--reuse-banks", type=Path)
    parser.add_argument("--workers", type=int, default=54)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    from scripts.iise_revision_sensitivity import authenticate, load_json, load_published_models, load_sensitivity_models, sha256, write_json
    from scripts.iise_revision_transfer import metrics, rank_scores
    from src.full_state_graph_bank_runner import generate_graph_kbe_bank, resolve_git_identity, verify_graph_kbe_bank_artifacts
    from src.graph_kbe_runtime import configure_formal_torch_runtime
    from src.oracle_diversity_round5 import load_oracle_round5_protocol
    from src.oracle_diversity_round5_runner import build_round5_fixed_contexts, compile_round5_primary_action_support
    from src.production_design_bridge import build_exact_action_graph_state_bank
    from src.production_design_runner import _build_params_from_frozen_config, _load_graph_bank_path_tapes, _load_pds3_frozen_predictors

    root = Path.cwd()
    commit = resolve_git_identity(root, require_clean=True)["source_commit"]
    design = load_json(args.design)
    authenticate(args.published_proposals, design["case1_proposals_sha256"])
    authenticate(args.frozen_truth, design["case1_truth_sha256"])
    protocol = load_oracle_round5_protocol(args.case_protocol, repo_root=root)
    configure_formal_torch_runtime(load_json(args.fit_protocol)["formal_runtime_evidence"])
    contexts = build_round5_fixed_contexts(protocol, repo_root=root)
    actions = compile_round5_primary_action_support(protocol, repo_root=root)["primary_actions"]
    original = load_json(args.published_proposals)
    if {row["action_id"] for row in actions} != set(original["primary_action_ids"]) or len(actions) != 18:
        raise ValueError("Experiment 1 comparison requires the original 18-action support")
    original_rows = {row["analysis_context_id"]: row for row in original["contexts"]}
    seeds = {row["unit_id"]: row for row in original["seed_manifest"]["rows"]}
    models = dict(zip((f"published_seed{seed}" for seed in design["model_seeds"]),
                      load_published_models(args.published, design, args.device), strict=True))
    production, _ = _load_pds3_frozen_predictors(development_model_dir=args.published.parent,
                                                  graph_protocol_path=args.fit_protocol, device=args.device)
    complete_counts = design["path_counts"][:-1] if args.published_full_control else design["path_counts"]
    if args.fits:
        models.update(load_sensitivity_models(args.fits, design, args.device, counts=complete_counts))
    args.output.mkdir(parents=True)
    receipts = []
    for index, context in enumerate(contexts):
        start = time.perf_counter()
        context_id = context["analysis_context_id"]
        config = context["proposal_config"]
        expected = original_rows[context_id]
        if expected["proposal_config_sha256"] != context["proposal_config_sha256"]:
            raise ValueError(f"Experiment 1 configured context changed: {context_id}")
        count, seed = seeds[context_id]["n_values"], seeds[context_id]["base_seed"]
        # Use compact paths on Windows while retaining the exact physical context ID.
        bank_name = f"c{index:02d}"
        if args.reuse_banks:
            earlier = load_json(args.reuse_banks / f"{bank_name}.json")
            bank_dir = args.reuse_banks / "banks" / bank_name
            authenticate(bank_dir / "sha256_manifest.json", earlier["bank_manifest_sha256"])
            verify_graph_kbe_bank_artifacts(bank_dir)
            bank_meta = load_json(bank_dir / "run_metadata.json")
        else:
            bank_dir = args.output / "banks" / bank_name
            bank_meta = generate_graph_kbe_bank(
                repo_root=root, output_dir=bank_dir, case_id=context_id, replicate=-1, n_rep=count,
                base_seed=seed, worker_slots=args.workers, target_fractions=(0.2, 0.5, 0.8),
                block_length=4, phase="iise_revision_sensitivity", evidence_partition="frozen_case1_proposal_seeds",
                config_override=config,
            )["metadata"]
        if bank_meta["seed_range"] != [seed, seed + count - 1] or bank_meta["workload_contract"]["source_config_sha256"] != context["proposal_config_sha256"]:
            raise ValueError(f"Proposal bank changes the frozen comparison: {context_id}")
        params = _build_params_from_frozen_config(config, source_commit=bank_meta["source_commit"])
        bank = build_exact_action_graph_state_bank(_load_graph_bank_path_tapes(bank_dir), params=params,
                                                   actions=actions, max_paths=count, max_states_per_path=12,
                                                   worker_slots=args.workers)
        path_ids, responses = predict_paths(bank, actions, models, args.device)
        groups = ["published", *(f"n{n}" for n in complete_counts if args.fits)]
        action_ids = [row["action_id"] for row in actions]
        action_by_id = {row["action_id"]: row for row in actions}
        means = {name: responses[:, i, :].mean(axis=-1) for i, name in enumerate(models)}
        for group in groups:
            means[group] = np.mean([means[f"{group}_seed{seed}"] for seed in design["model_seeds"]], axis=0)
        scores = {name: dict(zip(action_ids, values.tolist(), strict=True)) for name, values in means.items()}
        observed_order = [key for key in expected["ranking_candidates"]["budget_rankings"]["1"]["G2_KBE_1"] if key in action_by_id]
        expected_scores = {row["action_id"]: row["proposal_scores"]["G2_KBE_1"] for row in expected["proposal_rows"] if row["action_id"] in action_by_id}
        max_delta = max(abs(scores["published"][key] - expected_scores[key]) for key in action_ids)
        bank_rows = bank["rows"]
        check_action = "g_machine_plus_1"
        cross_check = production.graph_predictor([row["action_states"][check_action]["state"] for row in bank_rows])
        baseline = production.graph_predictor([row["baseline_state"] for row in bank_rows])
        implementation_delta = abs(scores["published"][check_action] - float(np.mean(cross_check - baseline)))
        if implementation_delta > design["published_prediction_absolute_tolerance"]:
            raise ValueError(f"Published inference adapter differs by {implementation_delta:.6g} in {context_id}")
        rankings = {name: rank_scores(values, action_by_id) for name, values in scores.items()}
        rankings["published_archived_order"] = observed_order
        np.savez_compressed(args.output / f"{bank_name}.npz", action_ids=np.asarray(action_ids), model_ids=np.asarray(list(models)),
                            path_ids=path_ids, path_balanced_responses=responses)
        receipt = {"case_id": context_id, "bank": bank_name, "bank_manifest_sha256": sha256(bank_dir / "sha256_manifest.json"),
                   "proposal_config_sha256": context["proposal_config_sha256"], "proposal_seed": seed,
                   "bank_source_commit": bank_meta["source_commit"], "scores": scores, "rankings": rankings,
                   "published_max_abs_score_delta": max_delta, "production_adapter_abs_delta": implementation_delta,
                   "historical_scores_reproduced": max_delta <= design["published_prediction_absolute_tolerance"],
                   "elapsed_seconds": time.perf_counter() - start}
        write_json(args.output / f"{bank_name}.json", receipt)
        receipts.append(receipt)
        print(f"Finished {bank_name} {context_id}; adapter delta {implementation_delta:.6g}; archived score delta {max_delta:.6g}", flush=True)
    write_json(args.output / "proposal_freeze.json", {"snapshot_commit": commit, "truth_read": False, "rows": receipts})
    truth = {row["analysis_context_id"]: row for row in load_json(args.frozen_truth)["assessments"]}
    if set(truth) != set(seeds) or len(receipts) != 8:
        raise ValueError("Case 1 original comparison context coverage changed")
    results = []
    for row in receipts:
        uplift = {action["action_id"]: action["delta_p_hat"] for action in truth[row["case_id"]]["paired_truth_rows"]}
        if set(uplift) != set(original["primary_action_ids"]):
            raise ValueError("Frozen truth and proposal supports differ")
        results.append({"case_id": row["case_id"], "rows": {name: metrics(order, uplift, k=5, tolerance=0.02)
                        for name, order in row["rankings"].items()}})
    summary = {}
    for name in results[0]["rows"]:
        summary[name] = {key: float(np.mean([row["rows"][name][key] for row in results])) for key in (
            "top_1_regret", "shortlist_regret", "top_1_near_optimal", "shortlist_near_optimal", "ndcg_at_k",
        )}
    write_json(args.output / "case1_sensitivity_summary.json", {
        "source_truth_sha256": sha256(args.frozen_truth), "per_model": summary, "per_context": results,
    })


if __name__ == "__main__":
    main()
