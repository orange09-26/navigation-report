from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize

import pilot
import benchmark_maps_v5 as maps_v5


def build_validation_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    families = ("office", "loop", "maze", "trap")
    for family_index, family in enumerate(families):
        for index, size in enumerate((21, 25)):
            seed = 150001 + family_index * 17011 + index * 4099
            for attempt in range(50):
                try:
                    spec = maps_v5._make_spec(
                        family,
                        "hard",
                        1100 + index,
                        seed + attempt * 3571,
                        size,
                    )
                except RuntimeError:
                    continue
                spec["id"] = f"reranker_val_{family}_{size}_{index + 1}"
                specs.append(spec)
                break
    return specs


def build_final_test_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    families = ("office", "loop", "maze", "trap")
    for family_index, family in enumerate(families):
        for index in range(4):
            size = 21 if index < 2 else 25
            seed = 230001 + family_index * 19009 + index * 6151
            for attempt in range(60):
                try:
                    spec = maps_v5._make_spec(
                        family,
                        "hard",
                        1300 + index,
                        seed + attempt * 3571,
                        size,
                    )
                except RuntimeError:
                    continue
                spec["id"] = f"reranker_test_{family}_{size}_{index + 1}"
                specs.append(spec)
                break
    return specs


def build_case(
    snapshot: dict[str, Any],
    predictors: Sequence[pilot.LogisticMapPredictor],
) -> dict[str, Any] | None:
    env = pilot.restore_env(snapshot)
    branches = pilot.build_branches(env)
    if len(branches) < 2:
        return None
    true_distance = pilot.true_distance_from_goal(env)
    finite = [
        branch["path_len"] + true_distance[branch["entry"]]
        for branch in branches
        if branch["entry"] in true_distance
    ]
    if not finite:
        return None
    cap = max(finite) + max(env.height, env.width)
    true_costs = np.asarray(
        [
            branch["path_len"] + true_distance.get(branch["entry"], cap)
            for branch in branches
        ],
        dtype=np.float64,
    )

    probabilities = [predictor.probabilities(env) for predictor in predictors]
    mean_probability = np.mean(probabilities, axis=0)
    model_distances = [
        pilot.soft_distance_from_goal(env, probability)
        for probability in probabilities
    ]
    free_probability = np.zeros_like(mean_probability)
    optimistic_distance = pilot.soft_distance_from_goal(env, free_probability)

    candidate_features: list[list[float]] = []
    model_costs: list[list[float]] = []
    optimistic_costs: list[float] = []
    prediction_uncertainty = float(np.mean(np.abs(mean_probability - 0.5)))
    for branch in branches:
        entry = branch["entry"]
        costs = [
            branch["path_len"] + distance.get(entry, 1e8)
            for distance in model_distances
        ]
        opt_cost = branch["path_len"] + optimistic_distance.get(entry, 1e8)
        risk = (
            0.46 * pilot.v5._unknown_neighbor_count(env, entry) / 4.0
            + 0.32
            * (pilot.v5._corridor_width(env, entry) <= 2)
        )
        model_costs.append(costs)
        optimistic_costs.append(opt_cost)
        candidate_features.append(
            [
                branch["path_len"] / 64.0,
                opt_cost / 64.0,
                mean(costs) / 64.0,
                float(np.std(costs)) / 64.0,
                min(costs) / 64.0,
                max(costs) / 64.0,
                risk,
                prediction_uncertainty,
                len(branches) / 12.0,
            ]
        )

    feature_array = np.asarray(candidate_features, dtype=np.float64)
    score_methods = {
        "no_prediction": np.asarray(optimistic_costs, dtype=np.float64),
        "logistic_mean": np.asarray(
            [mean(costs) for costs in model_costs], dtype=np.float64
        ),
    }
    best_index = pilot.choose_index(true_costs)
    second_best = min(
        cost
        for index, cost in enumerate(true_costs)
        if index != best_index
    )
    return {
        "key": [
            snapshot["map_id"],
            str(snapshot["episode"]),
            str(snapshot["step"]),
        ],
        "map_id": snapshot["map_id"],
        "episode": snapshot["episode"],
        "step": snapshot["step"],
        "branch_count": len(branches),
        "true_costs": true_costs,
        "best_true_cost": float(true_costs[best_index]),
        "best_second_gap": float(second_best - true_costs[best_index]),
        "features": feature_array,
        "model_costs": np.asarray(model_costs, dtype=np.float64),
        "score_methods": score_methods,
        "map_metrics": pilot.unseen_metrics(env, mean_probability),
    }


def fit_ranker(
    cases: Sequence[dict[str, Any]],
    l2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_features = np.concatenate([case["features"] for case in cases], axis=0)
    feature_mean = all_features.mean(axis=0)
    feature_std = all_features.std(axis=0)
    feature_std[feature_std < 1e-8] = 1.0
    differences = []
    for case in cases:
        features = (case["features"] - feature_mean) / feature_std
        costs = case["true_costs"]
        for better in range(len(costs)):
            for worse in range(len(costs)):
                if costs[better] + 0.02 < costs[worse]:
                    differences.append(features[better] - features[worse])
    differences_array = np.asarray(differences, dtype=np.float64)
    if not len(differences_array):
        raise RuntimeError("No trainable branch pairs")

    def objective(weights: np.ndarray) -> float:
        margins = differences_array @ weights
        return float(
            np.mean(np.logaddexp(0.0, margins))
            + l2 * np.dot(weights, weights)
        )

    result = minimize(
        objective,
        np.zeros(differences_array.shape[1], dtype=np.float64),
        method="L-BFGS-B",
    )
    return result.x, feature_mean, feature_std


def choose_method(
    case: dict[str, Any],
    method: str,
    weights: np.ndarray | None = None,
    feature_mean: np.ndarray | None = None,
    feature_std: np.ndarray | None = None,
    variance_weight: float = 0.0,
) -> dict[str, Any]:
    if method == "ranker":
        if weights is None or feature_mean is None or feature_std is None:
            raise ValueError("Ranker weights are required")
        scores = ((case["features"] - feature_mean) / feature_std) @ weights
    elif method == "logistic_mean_plus_std":
        model_costs = case["model_costs"]
        scores = model_costs.mean(axis=1) + variance_weight * model_costs.std(
            axis=1
        )
    else:
        scores = case["score_methods"][method]
    selected = pilot.choose_index(scores)
    selected_true = float(case["true_costs"][selected])
    regret = selected_true - float(case["best_true_cost"])
    return {
        "map_id": case["map_id"],
        "episode": case["episode"],
        "step": case["step"],
        "method": method,
        "branch_count": case["branch_count"],
        "selected_entry": selected,
        "true_cost": selected_true,
        "best_true_cost": case["best_true_cost"],
        "best_second_gap": case["best_second_gap"],
        "top1_correct": int(abs(regret) < 1e-9),
        "regret": regret,
        "regret_clipped": min(regret, 50.0),
        "ensemble_top1_agreement": 0.0,
        **case["map_metrics"],
    }


def aggregate(cases: Sequence[dict[str, Any]], method: str, **kwargs: Any) -> dict[str, float]:
    rows = [choose_method(case, method, **kwargs) for case in cases]
    regret = np.asarray([row["regret_clipped"] for row in rows])
    accuracy = np.asarray(
        [
            row["unseen_cell_accuracy"]
            for row in rows
            if method != "no_prediction"
        ]
    )
    finite_mask = np.isfinite(accuracy)
    correlation = None
    if len(accuracy[finite_mask]) >= 3:
        correlation = float(
            np.corrcoef(
                accuracy[finite_mask],
                regret[finite_mask],
            )[0, 1]
        )
    return {
        "method": method,
        "snapshots": len(rows),
        "unseen_cell_accuracy": (
            float(accuracy[finite_mask].mean())
            if len(accuracy[finite_mask])
            else None
        ),
        "branch_top1_accuracy": float(
            np.mean([row["top1_correct"] for row in rows])
        ),
        "mean_regret": float(regret.mean()),
        "median_regret": float(np.median(regret)),
        "p95_regret": float(np.quantile(regret, 0.95)),
        "corr_accuracy_regret": correlation,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=int, default=5)
    parser.add_argument("--train-episodes", type=int, default=3)
    parser.add_argument("--validation-episodes", type=int, default=3)
    parser.add_argument("--test-episodes", type=int, default=3)
    parser.add_argument("--out", default="results/reranker_pilot_v1")
    args = parser.parse_args()

    train_specs = pilot.build_train_specs()
    validation_specs = build_validation_specs()
    test_specs = build_final_test_specs()
    train_snapshots = pilot.generate_snapshots(
        train_specs,
        episodes_per_map=args.train_episodes,
        seed_base=73001,
        checkpoints=(7, 14, 21),
    )
    validation_snapshots = pilot.generate_snapshots(
        validation_specs,
        episodes_per_map=args.validation_episodes,
        seed_base=171001,
        checkpoints=(7, 14, 21),
    )
    test_snapshots = pilot.generate_snapshots(
        test_specs,
        episodes_per_map=args.test_episodes,
        seed_base=271001,
        checkpoints=(7, 14, 21),
    )
    predictors = [
        pilot.LogisticMapPredictor(model)
        for model in pilot.train_ensemble(
            train_snapshots, model_count=args.models
        )
    ]
    train_cases = [
        case
        for snapshot in train_snapshots
        if (case := build_case(snapshot, predictors)) is not None
    ]
    validation_cases = [
        case
        for snapshot in validation_snapshots
        if (case := build_case(snapshot, predictors)) is not None
    ]
    test_cases = [
        case
        for snapshot in test_snapshots
        if (case := build_case(snapshot, predictors)) is not None
    ]
    print(
        f"train_cases={len(train_cases)} "
        f"validation_cases={len(validation_cases)} "
        f"test_cases={len(test_cases)}",
        flush=True,
    )
    if not train_cases or not validation_cases or not test_cases:
        raise RuntimeError("Empty branch-case split")

    l2_values = (0.001, 0.01, 0.1, 1.0)
    fitted = {}
    validation_rows = []
    for l2 in l2_values:
        weights, feature_mean, feature_std = fit_ranker(train_cases, l2)
        fitted[l2] = (weights, feature_mean, feature_std)
        row = aggregate(
            validation_cases,
            "ranker",
            weights=weights,
            feature_mean=feature_mean,
            feature_std=feature_std,
        )
        row["l2"] = l2
        validation_rows.append(row)
    best_ranker = min(
        validation_rows,
        key=lambda row: (row["mean_regret"], -row["branch_top1_accuracy"]),
    )
    best_l2 = float(best_ranker["l2"])

    variance_rows = []
    for variance_weight in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
        row = aggregate(
            validation_cases,
            "logistic_mean_plus_std",
            variance_weight=variance_weight,
        )
        row["variance_weight"] = variance_weight
        variance_rows.append(row)
    best_variance = min(
        variance_rows,
        key=lambda row: (row["mean_regret"], -row["branch_top1_accuracy"]),
    )
    best_variance_weight = float(best_variance["variance_weight"])

    weights, feature_mean, feature_std = fitted[best_l2]
    methods = {
        "no_prediction": {},
        "logistic_mean": {},
        "logistic_mean_plus_std": {
            "variance_weight": best_variance_weight
        },
        "ranker": {
            "weights": weights,
            "feature_mean": feature_mean,
            "feature_std": feature_std,
        },
    }
    test_rows: list[dict[str, Any]] = []
    summary = []
    for method, kwargs in methods.items():
        summary.append(aggregate(test_cases, method, **kwargs))
        test_rows.extend(
            choose_method(case, method, **kwargs) for case in test_cases
        )

    out_dir = (Path(__file__).parent / args.out).resolve()
    pilot.write_outputs(
        out_dir,
        test_rows,
        summary,
        {
            "train_cases": len(train_cases),
            "validation_cases": len(validation_cases),
            "test_cases": len(test_cases),
            "models": args.models,
            "selected_l2": best_l2,
            "selected_variance_weight": best_variance_weight,
            "validation_ranker": validation_rows,
            "validation_variance": variance_rows,
            "note": (
                "Train/validation/test map-disjoint reranker pilot. "
                "The final test seeds were not used for model selection."
            ),
        },
    )
    (out_dir / "ranker_weights.json").write_text(
        json.dumps(
            {
                "weights": weights.tolist(),
                "feature_mean": feature_mean.tolist(),
                "feature_std": feature_std.tolist(),
                "l2": best_l2,
                "variance_weight": best_variance_weight,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    for row in summary:
        print(
            f"{row['method']}: top1={row['branch_top1_accuracy']:.4f} "
            f"regret={row['mean_regret']:.3f} p95={row['p95_regret']:.3f}"
        )
    print(f"results={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
