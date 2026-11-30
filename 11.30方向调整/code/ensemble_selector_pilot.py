from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import pilot
import unet_pilot
import benchmark_maps_v5 as maps_v5


def build_split_specs(
    prefix: str,
    seed_base: int,
    family_count: int,
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    families = ("office", "loop", "maze", "trap")
    for family_index, family in enumerate(families):
        for index in range(family_count):
            size = 21 if index % 2 == 0 else 25
            seed = seed_base + family_index * 21011 + index * 6151
            for attempt in range(60):
                try:
                    spec = maps_v5._make_spec(
                        family,
                        "hard",
                        1500 + index,
                        seed + attempt * 3571,
                        size,
                    )
                except RuntimeError:
                    continue
                spec["id"] = f"{prefix}_{family}_{size}_{index + 1}"
                specs.append(spec)
                break
    return specs


def load_predictors(
    model_dir: Path,
    model_count: int,
) -> tuple[list[pilot.LogisticMapPredictor], list[unet_pilot.TorchMapPredictor]]:
    logistic_models = json.loads(
        (model_dir / "logistic_ensemble.json").read_text(encoding="utf-8")
    )
    logistic = [
        pilot.LogisticMapPredictor(model) for model in logistic_models
    ]
    occupancy = []
    for index in range(model_count):
        model = unet_pilot.TinyUNet(base_channels=16)
        model.load_state_dict(
            torch.load(
                model_dir / f"unet_{index:02d}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        occupancy.append(unet_pilot.TorchMapPredictor(model))
    return logistic, occupancy


def method_cost_vector(
    env: pilot.v5.FixedBenchmarkEnv,
    branches: Sequence[dict[str, Any]],
    predictors: Sequence[Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probabilities = [predictor.probabilities(env) for predictor in predictors]
    distances = [
        pilot.soft_distance_from_goal(env, probability)
        for probability in probabilities
    ]
    model_costs = np.asarray(
        [
            [
                branch["path_len"]
                + distance.get(branch["entry"], 1e8)
                for distance in distances
            ]
            for branch in branches
        ],
        dtype=np.float64,
    )
    return (
        model_costs.mean(axis=1),
        model_costs.std(axis=1),
        np.mean(probabilities, axis=0),
    )


def top_margin(scores: np.ndarray) -> float:
    ordered = np.sort(scores)
    return float((ordered[1] - ordered[0]) / 64.0) if len(ordered) > 1 else 0.0


def build_case(
    snapshot: dict[str, Any],
    logistic_predictors: Sequence[pilot.LogisticMapPredictor],
    unet_predictors: Sequence[unet_pilot.TorchMapPredictor],
) -> dict[str, Any] | None:
    env = pilot.restore_env(snapshot)
    branches = pilot.build_branches(env)
    if len(branches) < 2:
        return None
    true_dist = pilot.true_distance_from_goal(env)
    finite = [
        branch["path_len"] + true_dist[branch["entry"]]
        for branch in branches
        if branch["entry"] in true_dist
    ]
    if not finite:
        return None
    cap = max(finite) + max(env.height, env.width)
    true_costs = np.asarray(
        [
            branch["path_len"] + true_dist.get(branch["entry"], cap)
            for branch in branches
        ],
        dtype=np.float64,
    )
    no_probability = np.zeros((env.height, env.width), dtype=np.float64)
    no_distance = pilot.soft_distance_from_goal(env, no_probability)
    no_scores = np.asarray(
        [
            branch["path_len"] + no_distance.get(branch["entry"], 1e8)
            for branch in branches
        ],
        dtype=np.float64,
    )
    logistic_scores, logistic_std, logistic_map = method_cost_vector(
        env, branches, logistic_predictors
    )
    unet_scores, unet_std, unet_map = method_cost_vector(
        env, branches, unet_predictors
    )
    method_scores = {
        "no_prediction": no_scores,
        "logistic": logistic_scores,
        "unet": unet_scores,
    }
    method_choices = {
        method: pilot.choose_index(scores)
        for method, scores in method_scores.items()
    }
    method_regrets = {
        method: float(true_costs[choice] - true_costs.min())
        for method, choice in method_choices.items()
    }
    best_method = min(
        method_regrets,
        key=lambda method: (
            method_regrets[method],
            {"logistic": 0, "unet": 1, "no_prediction": 2}[method],
        ),
    )
    logistic_choice = method_choices["logistic"]
    unet_choice = method_choices["unet"]
    no_choice = method_choices["no_prediction"]
    map_uncertainty = float(
        0.5
        * (
            np.mean(np.abs(logistic_map - 0.5))
            + np.mean(np.abs(unet_map - 0.5))
        )
    )
    disagreement = float(np.mean(np.abs(logistic_scores - unet_scores)) / 64.0)
    unknown_fraction = float(
        1.0
        - len(env.explored_cells)
        / max(1.0, env.height * env.width)
    )
    features = [
        len(branches) / 12.0,
        env.height / 32.0,
        env.width / 32.0,
        unknown_fraction,
        top_margin(logistic_scores),
        top_margin(unet_scores),
        top_margin(no_scores),
        float(logistic_std.mean()) / 64.0,
        float(unet_std.mean()) / 64.0,
        disagreement,
        map_uncertainty,
        1.0 if logistic_choice != unet_choice else 0.0,
        1.0 if logistic_choice != no_choice else 0.0,
        1.0 if unet_choice != no_choice else 0.0,
        float(abs(logistic_scores[logistic_choice] - unet_scores[unet_choice])) / 64.0,
    ]
    best_index = pilot.choose_index(true_costs)
    second_best = min(
        cost
        for index, cost in enumerate(true_costs)
        if index != best_index
    )
    return {
        "map_id": snapshot["map_id"],
        "episode": snapshot["episode"],
        "step": snapshot["step"],
        "features": np.asarray(features, dtype=np.float64),
        "best_method": best_method,
        "method_regrets": method_regrets,
        "method_choices": method_choices,
        "branch_count": len(branches),
        "best_second_gap": float(second_best - true_costs[best_index]),
        "map_metrics": pilot.unseen_metrics(env, logistic_map),
        "method_scores": {
            name: scores.tolist()
            for name, scores in method_scores.items()
        },
    }


def selector_candidates() -> list[dict[str, Any]]:
    return [
        {
            "name": "tree_depth1",
            "factory": lambda: DecisionTreeClassifier(
                max_depth=1, min_samples_leaf=8, class_weight="balanced"
            ),
        },
        {
            "name": "tree_depth2",
            "factory": lambda: DecisionTreeClassifier(
                max_depth=2, min_samples_leaf=6, class_weight="balanced"
            ),
        },
        {
            "name": "tree_depth3",
            "factory": lambda: DecisionTreeClassifier(
                max_depth=3, min_samples_leaf=5, class_weight="balanced"
            ),
        },
        {
            "name": "extra_trees",
            "factory": lambda: ExtraTreesClassifier(
                n_estimators=120,
                max_depth=4,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=20261129,
                n_jobs=-1,
            ),
        },
        {
            "name": "random_forest",
            "factory": lambda: RandomForestClassifier(
                n_estimators=120,
                max_depth=4,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=20261129,
                n_jobs=-1,
            ),
        },
        {
            "name": "logistic",
            "factory": lambda: make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=20261129,
                ),
            ),
        },
    ]


def evaluate_selector(
    model: Any,
    cases: Sequence[dict[str, Any]],
) -> dict[str, float]:
    regrets = []
    correct = []
    for case in cases:
        prediction = str(model.predict(case["features"][None, :])[0])
        regret = case["method_regrets"][prediction]
        regrets.append(min(regret, 50.0))
        correct.append(int(abs(regret) < 1e-9))
    return {
        "branch_top1_accuracy": float(np.mean(correct)),
        "mean_regret": float(np.mean(regrets)),
        "p95_regret": float(np.quantile(regrets, 0.95)),
    }


def evaluate_gate(
    cases: Sequence[dict[str, Any]],
    predictor: Any,
    threshold: float,
) -> dict[str, float]:
    regrets = []
    choices = []
    for case in cases:
        gain = float(
            predictor.predict(np.asarray(case["features"])[None, :])[0]
        )
        choice = "logistic" if gain > threshold else "no_prediction"
        choices.append(choice)
        regrets.append(min(case["method_regrets"][choice], 50.0))
    return {
        "branch_top1_accuracy": float(
            np.mean([regret == 0 for regret in regrets])
        ),
        "mean_regret": float(np.mean(regrets)),
        "p95_regret": float(np.quantile(regrets, 0.95)),
        "logistic_rate": float(
            np.mean([choice == "logistic" for choice in choices])
        ),
    }


def regression_candidates() -> list[dict[str, Any]]:
    return [
        {
            "name": "gain_ridge",
            "factory": lambda: make_pipeline(
                StandardScaler(), Ridge(alpha=10.0)
            ),
        },
        {
            "name": "gain_tree_depth3",
            "factory": lambda: DecisionTreeRegressor(
                max_depth=3,
                min_samples_leaf=7,
                random_state=20261129,
            ),
        },
        {
            "name": "gain_gradient_boosting",
            "factory": lambda: GradientBoostingRegressor(
                n_estimators=160,
                learning_rate=0.025,
                max_depth=2,
                min_samples_leaf=8,
                loss="huber",
                random_state=20261129,
            ),
        },
        {
            "name": "gain_extra_trees",
            "factory": lambda: ExtraTreesRegressor(
                n_estimators=120,
                max_depth=4,
                min_samples_leaf=6,
                random_state=20261129,
                n_jobs=-1,
            ),
        },
        {
            "name": "gain_random_forest",
            "factory": lambda: RandomForestRegressor(
                n_estimators=120,
                max_depth=4,
                min_samples_leaf=6,
                random_state=20261129,
                n_jobs=-1,
            ),
        },
    ]


def fixed_method_summary(
    cases: Sequence[dict[str, Any]],
    method: str,
) -> dict[str, float]:
    regrets = [
        min(case["method_regrets"][method], 50.0) for case in cases
    ]
    return {
        "branch_top1_accuracy": float(
            np.mean([regret == 0 for regret in regrets])
        ),
        "mean_regret": float(np.mean(regrets)),
        "p95_regret": float(np.quantile(regrets, 0.95)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument(
        "--model-dir",
        default="results/unet_pilot_v2_fair/models",
    )
    parser.add_argument("--out", default="results/ensemble_selector_v1")
    args = parser.parse_args()

    model_dir = (Path(__file__).parent / args.model_dir).resolve()
    logistic, unet = load_predictors(model_dir, args.models)
    split_specs = {
        "selector_train": build_split_specs(
            "selector_train", 310001, 2
        ),
        "selector_validation": build_split_specs(
            "selector_validation", 330001, 2
        ),
        "selector_test": build_split_specs(
            "selector_test", 350001, 3
        ),
    }
    snapshot_seed_bases = {
        "selector_train": 381001,
        "selector_validation": 401001,
        "selector_test": 421001,
    }
    cases_by_split: dict[str, list[dict[str, Any]]] = {}
    for split_name, specs in split_specs.items():
        snapshots = pilot.generate_snapshots(
            specs,
            episodes_per_map=args.episodes,
            seed_base=snapshot_seed_bases[split_name],
            checkpoints=(7, 14, 21),
        )
        cases_by_split[split_name] = [
            case
            for snapshot in snapshots
            if (case := build_case(snapshot, logistic, unet)) is not None
        ]
        print(
            f"{split_name}: maps={len(specs)} "
            f"snapshots={len(snapshots)} cases={len(cases_by_split[split_name])}",
            flush=True,
        )

    train_cases = cases_by_split["selector_train"]
    validation_cases = cases_by_split["selector_validation"]
    test_cases = cases_by_split["selector_test"]
    serialised_cases = {
        split_name: [
            {
                "map_id": case["map_id"],
                "episode": case["episode"],
                "step": case["step"],
                "features": case["features"].tolist(),
                "method_choices": case["method_choices"],
                "method_regrets": case["method_regrets"],
                "method_scores": case["method_scores"],
                "best_second_gap": case["best_second_gap"],
                "map_metrics": case["map_metrics"],
            }
            for case in cases
        ]
        for split_name, cases in cases_by_split.items()
    }
    out_dir = (Path(__file__).parent / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "selector_cases.json").write_text(
        json.dumps(serialised_cases, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    train_x = np.stack([case["features"] for case in train_cases])
    train_y = np.asarray([case["best_method"] for case in train_cases])
    validation_results = []
    fitted = {}
    for candidate in selector_candidates():
        model = candidate["factory"]()
        model.fit(train_x, train_y)
        result = evaluate_selector(model, validation_cases)
        result["name"] = candidate["name"]
        validation_results.append(result)
        fitted[candidate["name"]] = model
        print(
            f"validation {candidate['name']}: "
            f"top1={result['branch_top1_accuracy']:.4f} "
            f"regret={result['mean_regret']:.3f}",
            flush=True,
        )
    best = min(
        validation_results,
        key=lambda row: (row["mean_regret"], -row["branch_top1_accuracy"]),
    )
    best_model = fitted[best["name"]]

    gain_x = np.stack([case["features"] for case in train_cases])
    gain_y = np.asarray(
        [
            case["method_regrets"]["no_prediction"]
            - case["method_regrets"]["logistic"]
            for case in train_cases
        ],
        dtype=np.float64,
    )
    gain_validation_results = []
    gain_fitted = {}
    for candidate in regression_candidates():
        regressor = candidate["factory"]()
        if not hasattr(regressor, "predict"):
            raise TypeError(
                f"Regression candidate {candidate['name']} produced "
                f"{type(regressor).__name__}"
            )
        regressor.fit(gain_x, gain_y)
        gain_fitted[candidate["name"]] = regressor
        for threshold in (-0.5, 0.0, 0.25, 0.5, 1.0):
            result = evaluate_gate(validation_cases, regressor, threshold)
            result["name"] = candidate["name"]
            result["threshold"] = threshold
            gain_validation_results.append(result)
    best_gain = min(
        gain_validation_results,
        key=lambda row: (row["mean_regret"], -row["branch_top1_accuracy"]),
    )
    best_gain_model = gain_fitted[best_gain["name"]]

    summary = []
    for method in ("logistic", "unet", "no_prediction"):
        row = fixed_method_summary(test_cases, method)
        row["method"] = method
        summary.append(row)
    selector_result = evaluate_selector(best_model, test_cases)
    selector_result["method"] = f"selector_{best['name']}"
    summary.append(selector_result)
    gain_result = evaluate_gate(
        test_cases,
        best_gain_model,
        float(best_gain["threshold"]),
    )
    gain_result["method"] = (
        f"gain_gate_{best_gain['name']}_t{best_gain['threshold']}"
    )
    summary.append(gain_result)

    rows = []
    for case in test_cases:
        prediction = str(best_model.predict(case["features"][None, :])[0])
        regret = case["method_regrets"][prediction]
        rows.append(
            {
                "map_id": case["map_id"],
                "episode": case["episode"],
                "step": case["step"],
                "method": f"selector_{best['name']}",
                "selected_source": prediction,
                "branch_count": case["branch_count"],
                "top1_correct": int(abs(regret) < 1e-9),
                "regret": regret,
                "regret_clipped": min(regret, 50.0),
                "best_second_gap": case["best_second_gap"],
                **case["map_metrics"],
            }
        )
    pilot.write_outputs(
        out_dir,
        rows,
        summary,
        {
            "selector_train_cases": len(train_cases),
            "selector_validation_cases": len(validation_cases),
            "selector_test_cases": len(test_cases),
            "selected_selector": best["name"],
            "validation_results": validation_results,
            "selected_gain_gate": best_gain,
            "gain_validation_results": gain_validation_results,
            "train_label_counts": {
                label: int(np.sum(train_y == label))
                for label in sorted(set(train_y.tolist()))
            },
            "note": (
                "Map-disjoint meta-selector over logistic, occupancy U-Net "
                "and known-map optimism."
            ),
        },
    )
    (out_dir / "selector_cases.json").write_text(
        json.dumps(serialised_cases, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for row in summary:
        print(
            f"{row['method']}: top1={row['branch_top1_accuracy']:.4f} "
            f"regret={row['mean_regret']:.3f} p95={row['p95_regret']:.3f}"
        )
    print(f"selected={best['name']}")
    print(f"results={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
