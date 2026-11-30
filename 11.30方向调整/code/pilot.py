from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Iterable, Sequence

import numpy as np


MAPGPT_ROOT = Path(os.environ.get("MAPGPT_ROOT", "/home/orange"))
sys.path.insert(0, str(MAPGPT_ROOT))

import benchmark_maps_v5 as maps_v5
import mapgpt_v5 as v5
import mapgpt_v6 as v6
import mapgpt_v7 as v7
import map_prediction_v6 as mp6
from map_prediction_v6 import LogisticMapPredictor

Cell = tuple[int, int]
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def build_train_specs(count_per_family: int = 3) -> list[dict[str, Any]]:
    families = ("office", "loop", "maze", "trap")
    specs: list[dict[str, Any]] = []
    for family_index, family in enumerate(families):
        for index in range(count_per_family):
            seed = 91001 + family_index * 10007 + index * 7919
            for attempt in range(30):
                try:
                    spec = maps_v5._make_spec(
                        family, "medium", 400 + index, seed + attempt * 3571, 21
                    )
                except RuntimeError:
                    continue
                spec["id"] = f"pilot_train_{family}_{index + 1}"
                specs.append(spec)
                break
    return specs


def build_test_specs() -> list[dict[str, Any]]:
    manifest = json.loads(
        (MAPGPT_ROOT / "benchmark_maps_v5.json").read_text(encoding="utf-8")
    )
    specs = [dict(spec) for spec in manifest["maps"][:8]]
    for spec in specs:
        spec["id"] = "pilot_test_" + spec["id"]

    families = ("office", "loop", "maze", "trap")
    for family_index, family in enumerate(families):
        for index in range(2):
            seed = 120001 + family_index * 13007 + index * 7919
            for attempt in range(40):
                try:
                    spec = maps_v5._make_spec(
                        family,
                        "hard",
                        700 + index,
                        seed + attempt * 3571,
                        25,
                    )
                except RuntimeError:
                    continue
                spec["id"] = f"pilot_test25_{family}_{index + 1}"
                specs.append(spec)
                break
    return specs


def _take_snapshot(
    env: v5.FixedBenchmarkEnv,
    spec: dict[str, Any],
    step: int,
    episode: int,
) -> dict[str, Any]:
    return {
        "map_id": spec["id"],
        "episode": episode,
        "step": step,
        "height": env.height,
        "width": env.width,
        "grid": [row[:] for row in env.grid],
        "start": list(env.start),
        "goal": list(env.goal),
        "pose": [env.x, env.y, env.heading],
        "explored": sorted(env.explored_cells),
        "visited": [list(cell) for cell in env.visited_cells],
        "forward_steps": env.forward_steps,
        "split": "pilot",
    }


def generate_snapshots(
    specs: Sequence[dict[str, Any]],
    episodes_per_map: int,
    seed_base: int,
    checkpoints: Sequence[int],
) -> list[dict[str, Any]]:
    snapshots: list[dict[str, Any]] = []
    previous_obs_size = v5.d.OBS_SIZE
    v5.d.OBS_SIZE = 5
    try:
        for map_index, spec in enumerate(specs):
            for episode in range(episodes_per_map):
                env = v5.FixedBenchmarkEnv(spec)
                true_goal = tuple(env.goal)
                # Prevent random-walk collection from ending at the goal.
                env.goal = (-10, -10)
                rng = random.Random(seed_base + map_index * 1009 + episode * 37)
                checkpoint_set = set(checkpoints)
                for step in range(max(checkpoints)):
                    free_headings = []
                    for heading, (dx, dy) in enumerate(v5.DIRS):
                        if env.is_free(env.x + dx, env.y + dy):
                            free_headings.append(heading)
                    if not free_headings:
                        break
                    target_heading = rng.choice(free_headings)
                    if env.heading == target_heading:
                        action = v5.d.ACTION_FORWARD
                    else:
                        delta = (target_heading - env.heading) % 4
                        action = (
                            v5.d.ACTION_RIGHT
                            if delta == 1
                            else v5.d.ACTION_LEFT
                        )
                    env.step(action)
                    if step + 1 in checkpoint_set:
                        env.goal = true_goal
                        snapshots.append(
                            _take_snapshot(env, spec, step + 1, episode)
                        )
                        env.goal = (-10, -10)
    finally:
        v5.d.OBS_SIZE = previous_obs_size
    return snapshots


def restore_env(snapshot: dict[str, Any]) -> v5.FixedBenchmarkEnv:
    spec = {
        "id": snapshot["map_id"],
        "size": [snapshot["height"], snapshot["width"]],
        "start": snapshot["start"],
        "goal": snapshot["goal"],
        "metrics": {"shortest": 1, "junctions": 0, "dead_ends": 0},
        "ascii": ["#" * snapshot["width"] for _ in range(snapshot["height"])],
    }
    env = v5.FixedBenchmarkEnv(spec)
    env.grid = [list(row) for row in snapshot["grid"]]
    env.x, env.y, env.heading = snapshot["pose"]
    env.explored_cells = {tuple(cell) for cell in snapshot["explored"]}
    env.visited_cells = [tuple(cell) for cell in snapshot["visited"]]
    env.forward_steps = int(snapshot["forward_steps"])

    known_free = sorted(
        (x, y)
        for y in range(env.height)
        for x in range(env.width)
        if (x, y) in env.explored_cells and env.is_free(x, y)
    )
    env.topo_nodes = {cell: i for i, cell in enumerate(known_free)}
    env.topo_edges = set()
    for cell, pid in env.topo_nodes.items():
        for dx, dy in v5.DIRS:
            nb = (cell[0] + dx, cell[1] + dy)
            if nb in env.topo_nodes:
                qid = env.topo_nodes[nb]
                env.topo_edges.add((min(pid, qid), max(pid, qid)))
    env.next_place_id = len(env.topo_nodes)
    env.last_obs_text = env.render_local_observation()
    return env


def train_ensemble(
    train_snapshots: Sequence[dict[str, Any]],
    model_count: int = 5,
    seed: int = 20261128,
) -> list[dict[str, Any]]:
    x, y = mp6._training_matrix(train_snapshots)
    if not len(x):
        raise RuntimeError("No training samples were generated")
    rng = np.random.default_rng(seed)
    models: list[dict[str, Any]] = []
    sample_size = min(len(y), 45000)
    for model_index in range(model_count):
        indices = rng.choice(len(y), size=sample_size, replace=True)
        xb = x[indices]
        yb = y[indices]
        mean = xb.mean(axis=0)
        std = xb.std(axis=0)
        std[std < 1e-6] = 1.0
        z = (xb - mean) / std
        weights = np.zeros(z.shape[1], dtype=np.float64)
        weights[0] = -0.1

        wall_weight = 0.5 * len(yb) / max(1.0, float((yb == 1).sum()))
        free_weight = 0.5 * len(yb) / max(1.0, float((yb == 0).sum()))
        sample_weight = np.where(yb == 1, wall_weight, free_weight)
        lr = 0.06 + 0.01 * (model_index % 3)
        l2 = 1e-4 * (1 + model_index)
        for _ in range(220):
            logits = np.clip(z @ weights, -30, 30)
            pred = 1.0 / (1.0 + np.exp(-logits))
            grad = (
                z.T @ ((pred - yb) * sample_weight) / len(yb)
                + l2 * weights
            )
            weights -= lr * grad
        models.append(
            {
                "mean": mean.tolist(),
                "std": std.tolist(),
                "weights": weights.tolist(),
                "threshold": 0.5,
            }
        )
    return models


def soft_distance_from_goal(
    env: v5.FixedBenchmarkEnv,
    probability: np.ndarray,
) -> dict[Cell, float]:
    goal = tuple(env.goal)
    heap: list[tuple[float, Cell]] = [(0.0, goal)]
    distance: dict[Cell, float] = {goal: 0.0}
    while heap:
        cost, cell = heapq.heappop(heap)
        if cost != distance.get(cell):
            continue
        for dx, dy in DIRS:
            nb = (cell[0] + dx, cell[1] + dy)
            if not env.in_bounds(*nb):
                continue
            if nb in env.explored_cells and not env.is_free(*nb):
                continue
            p_wall = float(probability[nb[1], nb[0]])
            new_cost = cost + 1.0 + 7.0 * p_wall
            if new_cost < distance.get(nb, float("inf")):
                distance[nb] = new_cost
                heapq.heappush(heap, (new_cost, nb))
    return distance


def true_distance_from_goal(env: v5.FixedBenchmarkEnv) -> dict[Cell, int]:
    goal = tuple(env.goal)
    heap: list[tuple[int, Cell]] = [(0, goal)]
    distance: dict[Cell, int] = {goal: 0}
    while heap:
        cost, cell = heapq.heappop(heap)
        if cost != distance.get(cell):
            continue
        for dx, dy in DIRS:
            nb = (cell[0] + dx, cell[1] + dy)
            if not env.is_free(*nb):
                continue
            new_cost = cost + 1
            if new_cost < distance.get(nb, 10**9):
                distance[nb] = new_cost
                heapq.heappush(heap, (new_cost, nb))
    return distance


def build_branches(env: v5.FixedBenchmarkEnv) -> list[dict[str, Any]]:
    by_branch: dict[tuple[Cell, Cell], dict[str, Any]] = {}
    for cluster in v5.cluster_frontiers(env):
        for cell in cluster:
            path = v5.known_astar(env, cell)
            if path is None:
                continue
            branch_id = v7._branch_id(env, path)
            candidate = {
                "entry": cell,
                "path_len": len(path) - 1,
                "branch_id": branch_id,
            }
            old = by_branch.get(branch_id)
            if old is None or (
                candidate["path_len"], candidate["entry"]
            ) < (old["path_len"], old["entry"]):
                by_branch[branch_id] = candidate
    branches = list(by_branch.values())
    branches.sort(key=lambda row: (row["path_len"], row["entry"]))
    return branches[:12]


def unseen_metrics(
    env: v5.FixedBenchmarkEnv,
    probability: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    truth: list[int] = []
    scores: list[float] = []
    for y in range(env.height):
        for x in range(env.width):
            if (x, y) in env.explored_cells:
                continue
            truth.append(1 if not env.is_free(x, y) else 0)
            scores.append(float(probability[y, x]))
    if not truth:
        return {
            "unseen_cell_accuracy": 1.0,
            "balanced_accuracy": 1.0,
            "brier": 0.0,
        }
    truth_arr = np.asarray(truth, dtype=float)
    score_arr = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    pred = (score_arr >= threshold).astype(int)
    wall = truth_arr == 1
    free = ~wall
    wall_tpr = float((pred[wall] == 1).mean()) if wall.any() else 1.0
    free_tpr = float((pred[free] == 0).mean()) if free.any() else 1.0
    return {
        "unseen_cell_accuracy": float((pred == truth_arr).mean()),
        "balanced_accuracy": 0.5 * (wall_tpr + free_tpr),
        "brier": float(np.mean((score_arr - truth_arr) ** 2)),
    }


def choose_index(scores: Sequence[float]) -> int:
    return min(range(len(scores)), key=lambda index: (scores[index], index))


def evaluate_snapshot(
    snapshot: dict[str, Any],
    predictors: Sequence[LogisticMapPredictor],
    variance_weight: float,
    predictor_label: str = "logistic",
    method_prefix: str = "",
) -> list[dict[str, Any]]:
    env = restore_env(snapshot)
    branches = build_branches(env)
    if len(branches) < 2:
        return []

    true_distance = true_distance_from_goal(env)
    optimal_true = min(
        (
            branch["path_len"] + true_distance[branch["entry"]]
            for branch in branches
            if branch["entry"] in true_distance
        ),
        default=None,
    )
    if optimal_true is None:
        return []

    probabilities = [predictor.probabilities(env) for predictor in predictors]
    ensemble_probability = np.mean(probabilities, axis=0)
    model_distances = [
        soft_distance_from_goal(env, probability) for probability in probabilities
    ]
    mean_distance = soft_distance_from_goal(env, ensemble_probability)
    no_prediction_probability = np.full_like(ensemble_probability, 0.0)
    no_prediction_distance = soft_distance_from_goal(
        env, no_prediction_probability
    )

    ensemble_metrics = unseen_metrics(env, ensemble_probability)
    single_metrics = unseen_metrics(env, probabilities[0])
    method_scores: dict[str, list[float]] = defaultdict(list)
    method_extra: dict[str, list[float]] = defaultdict(list)
    for branch in branches:
        entry = branch["entry"]
        path_len = branch["path_len"]
        costs = [
            path_len + distance.get(entry, 1e8) for distance in model_distances
        ]
        method_extra["true_cost"].append(
            path_len + true_distance.get(entry, 1e8)
        )
        method_scores[f"{method_prefix}no_prediction"].append(
            path_len + no_prediction_distance.get(entry, 1e8)
        )
        method_scores[f"{method_prefix}single_{predictor_label}"].append(costs[0])
        method_scores[f"{method_prefix}ensemble_mean_probability"].append(
            path_len + mean_distance.get(entry, 1e8)
        )
        method_scores[f"{method_prefix}ensemble_mean_cost"].append(mean(costs))
        method_scores[f"{method_prefix}ensemble_median_cost"].append(
            float(np.median(costs))
        )
        method_scores[f"{method_prefix}ensemble_mean_plus_std"].append(
            mean(costs) + variance_weight * float(np.std(costs))
        )

    rows: list[dict[str, Any]] = []
    true_costs = method_extra["true_cost"]
    best_true = min(true_costs)
    best_index = choose_index(true_costs)
    second_true = min(
        cost
        for index, cost in enumerate(true_costs)
        if index != best_index
    )
    for method, scores in method_scores.items():
        selected = choose_index(scores)
        selected_true = true_costs[selected]
        regret = selected_true - best_true
        model_choices = [
            choose_index([path["path_len"] + distance.get(path["entry"], 1e8) for path in branches])
            for distance in model_distances
        ]
        if method.endswith("no_prediction"):
            method_metrics = {
                "unseen_cell_accuracy": float("nan"),
                "balanced_accuracy": float("nan"),
                "brier": float("nan"),
            }
        elif "single_" in method:
            method_metrics = single_metrics
        else:
            method_metrics = ensemble_metrics
        rows.append(
            {
                "map_id": snapshot["map_id"],
                "episode": snapshot["episode"],
                "step": snapshot["step"],
                "method": method,
                "branch_count": len(branches),
                "selected_entry": branches[selected]["entry"],
                "true_cost": selected_true,
                "best_true_cost": best_true,
                "best_second_gap": second_true - best_true,
                "top1_correct": int(abs(regret) < 1e-9),
                "regret": regret,
                "regret_clipped": min(regret, 50.0),
                "ensemble_top1_agreement": float(
                    sum(choice == selected for choice in model_choices)
                    / len(model_choices)
                ),
                **method_metrics,
            }
        )
    return rows


def summarize(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for method in sorted({row["method"] for row in rows}):
        selected = [row for row in rows if row["method"] == method]
        accuracy = np.asarray(
            [row["unseen_cell_accuracy"] for row in selected], dtype=float
        )
        finite_accuracy = accuracy[np.isfinite(accuracy)]
        regret = np.asarray([row["regret_clipped"] for row in selected], dtype=float)
        finite_mask = np.isfinite(accuracy)
        finite_regret = regret[finite_mask]
        correlation = (
            float(np.corrcoef(finite_accuracy, finite_regret)[0, 1])
            if len(finite_accuracy) >= 3
            and np.std(finite_accuracy) > 1e-12
            and np.std(finite_regret) > 1e-12
            else None
        )
        summary.append(
            {
                "method": method,
                "snapshots": len(selected),
                "unseen_cell_accuracy": (
                    float(finite_accuracy.mean())
                    if len(finite_accuracy)
                    else None
                ),
                "balanced_accuracy": (
                    float(
                        np.nanmean(
                            [row["balanced_accuracy"] for row in selected]
                        )
                    )
                    if len(finite_accuracy)
                    else None
                ),
                "brier": (
                    float(np.nanmean([row["brier"] for row in selected]))
                    if len(finite_accuracy)
                    else None
                ),
                "branch_top1_accuracy": float(
                    np.mean([row["top1_correct"] for row in selected])
                ),
                "mean_regret": float(regret.mean()),
                "median_regret": float(np.median(regret)),
                "p95_regret": float(np.quantile(regret, 0.95)),
                "mean_ensemble_top1_agreement": float(
                    np.mean([row["ensemble_top1_agreement"] for row in selected])
                ),
                "corr_accuracy_regret": correlation,
            }
        )
    return summary


def write_outputs(
    out_dir: Path,
    per_snapshot: Sequence[dict[str, Any]],
    summary: Sequence[dict[str, Any]],
    metadata: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(
            {"metadata": metadata, "summary": summary},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    with (out_dir / "per_snapshot.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_snapshot[0]))
        writer.writeheader()
        writer.writerows(per_snapshot)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-count", type=int, default=5)
    parser.add_argument("--variance-weight", type=float, default=2.0)
    parser.add_argument("--train-episodes", type=int, default=2)
    parser.add_argument("--test-episodes", type=int, default=3)
    parser.add_argument("--out", default="results/pilot_v1")
    args = parser.parse_args()

    train_specs = build_train_specs()
    test_specs = build_test_specs()
    train_snapshots = generate_snapshots(
        train_specs,
        episodes_per_map=args.train_episodes,
        seed_base=33001,
        checkpoints=(6, 12, 20),
    )
    test_snapshots = generate_snapshots(
        test_specs,
        episodes_per_map=args.test_episodes,
        seed_base=55001,
        checkpoints=(7, 14, 21),
    )
    print(
        f"train_maps={len(train_specs)} train_snapshots={len(train_snapshots)} "
        f"test_maps={len(test_specs)} test_snapshots={len(test_snapshots)}",
        flush=True,
    )

    models = train_ensemble(train_snapshots, model_count=args.model_count)
    predictors = [LogisticMapPredictor(model) for model in models]
    rows: list[dict[str, Any]] = []
    for index, snapshot in enumerate(test_snapshots):
        rows.extend(
            evaluate_snapshot(snapshot, predictors, args.variance_weight)
        )
        if (index + 1) % 10 == 0:
            print(f"evaluated_snapshots={index + 1}/{len(test_snapshots)}", flush=True)
    if not rows:
        raise RuntimeError("No snapshot produced at least two valid branches")

    summary = summarize(rows)
    out_dir = (Path(__file__).parent / args.out).resolve()
    metadata = {
        "train_maps": len(train_specs),
        "test_maps": len(test_specs),
        "train_snapshots": len(train_snapshots),
        "test_snapshots": len(test_snapshots),
        "evaluated_choice_rows": len(rows),
        "models": args.model_count,
        "variance_weight": args.variance_weight,
        "note": (
            "Zero-stage logistic ensemble pilot; branch cost is an offline "
            "proxy using one representative per macro branch."
        ),
    }
    write_outputs(out_dir, rows, summary, metadata)
    for row in summary:
        accuracy_text = (
            f"{row['unseen_cell_accuracy']:.4f}"
            if row["unseen_cell_accuracy"] is not None
            else "n/a"
        )
        correlation_text = (
            f"{row['corr_accuracy_regret']:.3f}"
            if row["corr_accuracy_regret"] is not None
            else "n/a"
        )
        print(
            f"{row['method']}: acc={accuracy_text} "
            f"top1={row['branch_top1_accuracy']:.4f} "
            f"regret={row['mean_regret']:.3f} "
            f"corr={correlation_text}"
        )
    print(f"results={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
