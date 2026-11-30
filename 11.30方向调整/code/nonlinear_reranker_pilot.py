from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge

import pilot
import reranker_pilot as rerank


def flatten_cases(
    cases: Sequence[dict[str, Any]],
    target_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    features = []
    targets = []
    for case in cases:
        candidate_features = case["features"]
        costs = case["true_costs"]
        if target_mode == "cost":
            targets_for_case = costs / 64.0
        elif target_mode == "rank":
            order = np.argsort(np.argsort(costs, kind="stable"))
            targets_for_case = order / max(1, len(costs) - 1)
        else:
            raise ValueError(target_mode)
        features.extend(candidate_features.tolist())
        targets.extend(np.asarray(targets_for_case).tolist())
    return (
        np.asarray(features, dtype=np.float64),
        np.asarray(targets, dtype=np.float64),
    )


def evaluate_model(
    cases: Sequence[dict[str, Any]],
    model: Any,
) -> dict[str, float]:
    rows = []
    for case in cases:
        scores = model.predict(case["features"])
        selected = pilot.choose_index(scores)
        selected_cost = float(case["true_costs"][selected])
        regret = selected_cost - float(case["best_true_cost"])
        rows.append(
            {
                "top1": int(abs(regret) < 1e-9),
                "regret": min(regret, 50.0),
            }
        )
    regrets = np.asarray([row["regret"] for row in rows])
    return {
        "branch_top1_accuracy": float(
            np.mean([row["top1"] for row in rows])
        ),
        "mean_regret": float(regrets.mean()),
        "p95_regret": float(np.quantile(regrets, 0.95)),
    }


def model_candidates(random_state: int) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for target_mode in ("rank", "cost"):
        candidates.extend(
            [
                {
                    "name": f"extra_trees_{target_mode}_d4",
                    "target": target_mode,
                    "factory": lambda: ExtraTreesRegressor(
                        n_estimators=300,
                        max_depth=4,
                        min_samples_leaf=2,
                        max_features=0.8,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                },
                {
                    "name": f"extra_trees_{target_mode}_d6",
                    "target": target_mode,
                    "factory": lambda: ExtraTreesRegressor(
                        n_estimators=300,
                        max_depth=6,
                        min_samples_leaf=2,
                        max_features=1.0,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                },
                {
                    "name": f"random_forest_{target_mode}_d5",
                    "target": target_mode,
                    "factory": lambda: RandomForestRegressor(
                        n_estimators=300,
                        max_depth=5,
                        min_samples_leaf=2,
                        max_features=0.8,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                },
                {
                    "name": f"gradient_boosting_{target_mode}_d2",
                    "target": target_mode,
                    "factory": lambda: GradientBoostingRegressor(
                        n_estimators=180,
                        learning_rate=0.03,
                        max_depth=2,
                        min_samples_leaf=3,
                        loss="huber",
                        random_state=random_state,
                    ),
                },
                {
                    "name": f"ridge_{target_mode}",
                    "target": target_mode,
                    "factory": lambda: Ridge(alpha=10.0),
                },
            ]
        )
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=int, default=5)
    parser.add_argument("--out", default="results/nonlinear_reranker_v1")
    args = parser.parse_args()

    train_specs = pilot.build_train_specs()
    validation_specs = rerank.build_validation_specs()
    test_specs = rerank.build_final_test_specs()
    train_snapshots = pilot.generate_snapshots(
        train_specs, 3, 73001, (7, 14, 21)
    )
    validation_snapshots = pilot.generate_snapshots(
        validation_specs, 3, 171001, (7, 14, 21)
    )
    test_snapshots = pilot.generate_snapshots(
        test_specs, 3, 271001, (7, 14, 21)
    )
    predictors = [
        pilot.LogisticMapPredictor(model)
        for model in pilot.train_ensemble(train_snapshots, model_count=args.models)
    ]
    train_cases = [
        case
        for snapshot in train_snapshots
        if (case := rerank.build_case(snapshot, predictors)) is not None
    ]
    validation_cases = [
        case
        for snapshot in validation_snapshots
        if (case := rerank.build_case(snapshot, predictors)) is not None
    ]
    test_cases = [
        case
        for snapshot in test_snapshots
        if (case := rerank.build_case(snapshot, predictors)) is not None
    ]
    print(
        f"train_cases={len(train_cases)} validation_cases={len(validation_cases)} "
        f"test_cases={len(test_cases)}",
        flush=True,
    )

    validation_results = []
    fitted_models = {}
    for candidate_index, candidate in enumerate(model_candidates(20261129)):
        x_train, y_train = flatten_cases(train_cases, candidate["target"])
        model = candidate["factory"]()
        model.fit(x_train, y_train)
        result = evaluate_model(validation_cases, model)
        result.update(
            {
                "name": candidate["name"],
                "target": candidate["target"],
                "train_rows": len(y_train),
            }
        )
        validation_results.append(result)
        fitted_models[candidate["name"]] = model
        print(
            f"validation {candidate['name']}: "
            f"top1={result['branch_top1_accuracy']:.4f} "
            f"regret={result['mean_regret']:.3f}",
            flush=True,
        )
    best_validation = min(
        validation_results,
        key=lambda row: (row["mean_regret"], -row["branch_top1_accuracy"]),
    )
    best_model = fitted_models[best_validation["name"]]

    baseline_specs = {
        "no_prediction": {},
        "logistic_mean": {},
        "logistic_mean_plus_std": {"variance_weight": 1.0},
    }
    baseline_rows: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for method, kwargs in baseline_specs.items():
        summary.append(rerank.aggregate(test_cases, method, **kwargs))
        baseline_rows.extend(
            rerank.choose_method(case, method, **kwargs)
            for case in test_cases
        )

    nonlinear_rows = []
    for case in test_cases:
        scores = best_model.predict(case["features"])
        selected = pilot.choose_index(scores)
        regret = float(case["true_costs"][selected]) - float(
            case["best_true_cost"]
        )
        nonlinear_rows.append(
            {
                "map_id": case["map_id"],
                "episode": case["episode"],
                "step": case["step"],
                "method": f"nonlinear_{best_validation['name']}",
                "branch_count": case["branch_count"],
                "selected_entry": selected,
                "true_cost": float(case["true_costs"][selected]),
                "best_true_cost": float(case["best_true_cost"]),
                "best_second_gap": float(case["best_second_gap"]),
                "top1_correct": int(abs(regret) < 1e-9),
                "regret": regret,
                "regret_clipped": min(regret, 50.0),
                "ensemble_top1_agreement": 0.0,
                **case["map_metrics"],
            }
        )
    regrets = np.asarray(
        [row["regret_clipped"] for row in nonlinear_rows]
    )
    summary.append(
        {
            "method": f"nonlinear_{best_validation['name']}",
            "snapshots": len(nonlinear_rows),
            "unseen_cell_accuracy": float(
                np.mean(
                    [row["unseen_cell_accuracy"] for row in nonlinear_rows]
                )
            ),
            "branch_top1_accuracy": float(
                np.mean([row["top1_correct"] for row in nonlinear_rows])
            ),
            "mean_regret": float(regrets.mean()),
            "median_regret": float(np.median(regrets)),
            "p95_regret": float(np.quantile(regrets, 0.95)),
            "corr_accuracy_regret": float(
                np.corrcoef(
                    [row["unseen_cell_accuracy"] for row in nonlinear_rows],
                    regrets,
                )[0, 1]
            ),
        }
    )

    out_dir = (Path(__file__).parent / args.out).resolve()
    pilot.write_outputs(
        out_dir,
        baseline_rows + nonlinear_rows,
        summary,
        {
            "train_cases": len(train_cases),
            "validation_cases": len(validation_cases),
            "test_cases": len(test_cases),
            "selected_model": best_validation["name"],
            "validation_results": validation_results,
            "note": "Nonlinear candidate reranker selected only on validation maps.",
        },
    )
    for row in summary:
        print(
            f"{row['method']}: top1={row['branch_top1_accuracy']:.4f} "
            f"regret={row['mean_regret']:.3f} p95={row['p95_regret']:.3f}"
        )
    print(f"selected={best_validation['name']}")
    print(f"results={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
