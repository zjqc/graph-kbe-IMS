"""Fit and freeze new-layout Graph-KBE rankings without reading evaluation outcomes."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np

from scripts.iise_revision_sensitivity import (
    FitLog, authenticate, load_published_models, training_parameters, whole_path_subsets,
)
from scripts.iise_revision_sensitivity_screen import predict_paths
from scripts.iise_revision_transfer import file_hash, load_json, rank_scores, write_json
from src.full_state_graph_bank_runner import (
    generate_graph_kbe_bank, resolve_git_identity, verify_graph_kbe_bank_artifacts,
)
from src.full_state_graph_contract import canonical_sha256
from src.full_state_graph_kbe import _fit_graph_ensemble_member, materialize_full_state_kbe_dataset
from src.full_state_graph_model import _coalesced_full_state_graph_transfer_mode, save_full_state_graph_checkpoint
from src.graph_kbe_runtime import configure_formal_torch_runtime
from src.production_design_bridge import build_exact_action_graph_state_bank
from src.production_design_runner import _build_params_from_frozen_config, _load_graph_bank_path_tapes


def fit_rankings(args):
    design = load_json(args.design)
    e1 = design["e1"]
    transfer = load_json(args.transfer_design)
    sensitivity = load_json(args.sensitivity_design)
    authenticate(args.proposal_root / "proposal_freeze.json", design["transfer_proposal_sha256"])
    authenticate(args.protocol, design["fit_protocol_sha256"])
    frozen = load_json(args.proposal_root / "proposal_freeze.json")
    if frozen["truth_opened"] or frozen["actions"] != transfer["actions"] or frozen["design_sha256"] != file_hash(args.transfer_design):
        raise ValueError("New layouts require the certified transfer proposal freeze")
    protocol = load_json(args.protocol)
    configure_formal_torch_runtime(protocol["formal_runtime_evidence"])
    candidate, training = training_parameters(protocol, sensitivity)
    cells = {cell["cell_id"]: cell for cell in frozen["cells"]}
    cell = cells[args.cell]
    config = cell["config"]
    if canonical_sha256(config) != cell["config_sha256"]:
        raise ValueError("Transfer cell configuration has changed")
    count = e1["path_counts"][-1]
    seed = e1["development_base_seeds"][args.cell]
    occupied = [range(c["proposal_base_seed"], c["proposal_base_seed"] + frozen["proposal_paths"]) for c in cells.values()]
    occupied += [
        range(s, s + transfer["pairs_per_replication"])
        for s in (
            transfer["truth_seed_root"] + i * transfer["seed_stride"]
            for i in range(len(cells) * transfer["replications"])
        )
    ]
    occupied += [range(s, s + count) for key, s in e1["development_base_seeds"].items() if key != args.cell]
    if any(seed < r.stop and r.start < seed + count for r in occupied):
        raise ValueError("Development seeds overlap an existing path bank")
    root = Path.cwd()
    commit = resolve_git_identity(root, require_clean=True)["source_commit"]
    proposal_bank = args.proposal_root / "banks" / args.cell
    authenticate(proposal_bank / "sha256_manifest.json", cell["bank_manifest_sha256"])
    verify_graph_kbe_bank_artifacts(proposal_bank)
    args.output.mkdir(parents=True)
    bank = args.output / "bank"
    start = time.perf_counter()
    bank_meta = generate_graph_kbe_bank(
        repo_root=root, output_dir=bank, case_id=args.cell, replicate=0, n_rep=count,
        base_seed=seed, worker_slots=args.workers, target_fractions=tuple(e1["target_fractions"]),
        block_length=e1["block_length"], phase="iise_revision_refit",
        evidence_partition="new_layout_development_before_frozen_truth_access", config_override=config,
    )["metadata"]
    bank_seconds = time.perf_counter() - start
    verify_graph_kbe_bank_artifacts(bank)
    if (bank_meta["seed_range"] != [seed, seed + count - 1]
            or bank_meta["workload_contract"]["source_config_sha256"] != cell["config_sha256"]):
        raise ValueError("New development bank differs from the frozen design")
    start = time.perf_counter()
    dataset = materialize_full_state_kbe_dataset(
        _load_graph_bank_path_tapes(bank), expected_rows_per_path=e1["rows_per_path"],
        source_commit=commit, source_data_identity=bank_meta["scientific_result_sha256"],
    )
    materialization_seconds = time.perf_counter() - start
    subsets = whole_path_subsets(dataset["path_ids"], e1["path_counts"], e1["subset_seed"])
    provenance = {
        "cell": args.cell, "config_sha256": cell["config_sha256"], "seed_range": bank_meta["seed_range"],
        "bank_manifest_sha256": file_hash(bank / "sha256_manifest.json"), "dataset_sha256": dataset["dataset_sha256"],
        "graph_context_sha256": dataset["graph_context_sha256"], "bank_seconds": bank_seconds,
        "materialization_seconds": materialization_seconds, "subsets": {
            str(n): {"path_ids": ids.tolist(), "source_path_ids": dataset["source_path_id_by_path"][ids].tolist(),
                     "positive_paths": int(dataset["path_outcomes"][ids].sum())}
            for n, ids in subsets.items()
        },
    }
    write_json(args.output / "development.json", provenance)
    print(f"{args.cell}: development bank ready, {provenance['seed_range']}", flush=True)

    start = time.perf_counter()
    actions = frozen["actions"]
    actions_by_id = {action["action_id"]: action for action in actions}
    params = _build_params_from_frozen_config(config, source_commit=cell["bank_metadata"]["source_commit"])
    state_bank = build_exact_action_graph_state_bank(
        _load_graph_bank_path_tapes(proposal_bank), params=params, actions=actions, max_paths=frozen["proposal_paths"],
        max_states_per_path=e1["rows_per_path"], worker_slots=args.workers,
    )
    if (state_bank["path_count"] != frozen["proposal_paths"]
            or state_bank["state_count"] != frozen["proposal_paths"] * e1["rows_per_path"]
            or not all(row["action_states"]["no_action"]["validation"]["no_action_identity_preserved"]
                       for row in state_bank["rows"])):
        raise ValueError("New-layout scoring requires all archived proposal rows")
    closure_seconds = time.perf_counter() - start
    seeds = sensitivity["model_seeds"]
    published = dict(zip(seeds, load_published_models(args.published_ensemble, sensitivity, args.device), strict=True))
    action_ids = list(actions_by_id)
    start = time.perf_counter()
    ids, anchor = predict_paths(state_bank, actions, published, args.device)
    anchor_scores = dict(zip(action_ids, anchor.mean(axis=(1, 2)).tolist(), strict=True))
    old_scores = {row["action_id"]: row["proposal_scores"]["G2_KBE_1"] for row in cell["proposal"]["actions"]}
    anchor_error = max(abs(anchor_scores[key] - old_scores[key]) for key in action_ids)
    if (anchor_error > sensitivity["published_prediction_absolute_tolerance"]
            or rank_scores(anchor_scores, actions_by_id) != cell["rankings"]["G2_KBE_1"]):
        raise ValueError(f"Certified weights did not reproduce the archived proposals: {anchor_error}")
    write_json(args.output / "frozen_anchor.json", {
        "scores": anchor_scores, "ranking": cell["rankings"]["G2_KBE_1"],
        "archived_score_max_abs_delta": anchor_error, "scoring_seconds": time.perf_counter() - start,
    })
    runs = {}
    for mode, epochs in e1["epochs"].items():
        fine_tune = mode == "fine_tune"
        learning_rate = training["learning_rate"] * (e1["fine_tune_learning_rate_multiplier"] if fine_tune else 1)
        for n, paths in subsets.items():
            arm = f"{mode}_{n}"
            models, receipts = {}, []
            for model_seed in seeds:
                fit_id = f"{arm}_{model_seed}"
                folder = args.output / fit_id
                folder.mkdir()
                log = FitLog(folder / "epochs.jsonl")
                with _coalesced_full_state_graph_transfer_mode(True):
                    models[model_seed] = _fit_graph_ensemble_member(
                        dataset, candidate_value=candidate, training_value={**training, "learning_rate": learning_rate},
                        all_paths=paths, seed=model_seed, epochs=epochs, device=args.device, fit_tracker=log,
                        fit_id=fit_id, phase="iise_revision_refit", prefetch_batches=True,
                        initial_state_dict=published[model_seed].state_dict() if fine_tune else None,
                    )
                receipt = log.snapshot()
                expected = epochs * math.ceil(n / training["batch_paths"]), epochs * n, epochs * n * e1["rows_per_path"]
                if (receipt["optimizer_steps"], receipt["path_exposures"], receipt["row_exposures"]) != expected:
                    raise ValueError(f"Fit exposures differ from the frozen design: {fit_id}")
                metadata = save_full_state_graph_checkpoint(
                    models[model_seed], folder / "weights.pt", folder / "checkpoint.json",
                    context_sha256=dataset["graph_context_sha256"], source_commit=commit, seed=model_seed,
                )
                receipt.update(seed=model_seed, learning_rate=learning_rate, weights_sha256=metadata["weights_sha256"],
                               dataset_sha256=dataset["dataset_sha256"])
                write_json(folder / "complete.json", receipt)
                receipts.append(receipt)
            start = time.perf_counter()
            path_ids, response = predict_paths(state_bank, actions, models, args.device)
            if not np.array_equal(path_ids, ids):
                raise ValueError("Refit changed proposal path order")
            scores = dict(zip(action_ids, response.mean(axis=(1, 2)).tolist(), strict=True))
            np.savez_compressed(args.output / f"{arm}.npz", path_ids=path_ids, action_ids=action_ids,
                                model_seeds=seeds, path_responses=response)
            arm_result = {
                "path_count": n, "mode": mode, "scores": scores, "ranking": rank_scores(scores, actions_by_id),
                "fits": receipts, "scoring_seconds": time.perf_counter() - start,
                "path_scores_sha256": file_hash(args.output / f"{arm}.npz"),
            }
            write_json(args.output / f"{arm}.json", arm_result)
            runs[arm] = arm_result
            print(f"{args.cell}: {arm} ranking frozen", flush=True)
    write_json(args.output / "refit_freeze.json", {
        "cell": args.cell, "design_sha256": file_hash(args.design), "snapshot_commit": commit,
        "transfer_proposal_sha256": design["transfer_proposal_sha256"], "truth_opened": False,
        "development_sha256": file_hash(args.output / "development.json"),
        "frozen_anchor_sha256": file_hash(args.output / "frozen_anchor.json"),
        "closure_seconds": closure_seconds, "runs": runs,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "proposal-root", "transfer-design", "sensitivity-design", "protocol", "published-ensemble", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    fit_rankings(parser.parse_args())
