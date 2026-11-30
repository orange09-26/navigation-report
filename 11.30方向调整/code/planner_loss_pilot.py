from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import pilot
import unet_pilot
import mapgpt_v5 as v5


MAX_BRANCHES = 12
VALUE_SCALE = 64.0


def attach_branch_features(
    env: v5.FixedBenchmarkEnv,
    branches: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    for branch in branches:
        entry = branch["entry"]
        branch["features"] = [
            branch["path_len"] / VALUE_SCALE,
            v5.manhattan(entry, tuple(env.goal)) / VALUE_SCALE,
            v5._unknown_neighbor_count(env, entry) / 4.0,
            v5._corridor_width(env, entry) / 4.0,
            v5.optimistic_distance(env, entry, tuple(env.goal)) / VALUE_SCALE,
        ]
    return list(branches)


def branch_targets(snapshot: dict[str, Any]) -> dict[str, Any]:
    env = pilot.restore_env(snapshot)
    branches = attach_branch_features(env, pilot.build_branches(env))
    true_dist = pilot.true_distance_from_goal(env)
    finite = [
        branch["path_len"] + true_dist[branch["entry"]]
        for branch in branches
        if branch["entry"] in true_dist
    ]
    if not finite:
        return {
            "branches": [],
            "true_costs": [],
            "true_distance": true_dist,
        }
    cap = max(finite) + max(env.height, env.width)
    true_costs = [
        (
            branch["path_len"] + true_dist[branch["entry"]]
            if branch["entry"] in true_dist
            else cap
        )
        for branch in branches
    ]
    return {
        "branches": branches,
        "true_costs": true_costs,
        "true_distance": true_dist,
        "cap": cap,
    }


def multitask_tensors(
    snapshot: dict[str, Any],
    branch_data: dict[str, Any],
    rng: random.Random | None,
) -> dict[str, np.ndarray]:
    x, occupancy_target, occupancy_mask = unet_pilot.canvas_inputs(
        snapshot, rng=None
    )
    height = int(snapshot["height"])
    width = int(snapshot["width"])
    grid = np.asarray(snapshot["grid"], dtype=np.int16)
    value_target = np.zeros((1, unet_pilot.CANVAS_SIZE, unet_pilot.CANVAS_SIZE), dtype=np.float32)
    value_mask = np.zeros_like(value_target)
    true_dist = branch_data["true_distance"]
    for y in range(height):
        for x_cell in range(width):
            if grid[y, x_cell] != int(v5.d.FREE):
                continue
            cell = (x_cell, y)
            if cell not in true_dist:
                continue
            value_target[0, y, x_cell] = min(
                1.5, true_dist[cell] / VALUE_SCALE
            )
            value_mask[0, y, x_cell] = 1.0

    branches = branch_data["branches"][:MAX_BRANCHES]
    costs = branch_data["true_costs"][:MAX_BRANCHES]
    points = np.zeros((MAX_BRANCHES, 2), dtype=np.int64)
    branch_mask = np.zeros((MAX_BRANCHES,), dtype=np.float32)
    branch_costs = np.zeros((MAX_BRANCHES,), dtype=np.float32)
    branch_features = np.zeros((MAX_BRANCHES, 5), dtype=np.float32)
    for index, (branch, cost) in enumerate(zip(branches, costs)):
        bx, by = branch["entry"]
        points[index] = [bx, by]
        branch_mask[index] = 1.0
        branch_costs[index] = float(cost) / VALUE_SCALE
        branch_features[index] = np.asarray(
            branch["features"], dtype=np.float32
        )

    if rng is not None:
        flip_x = rng.random() < 0.5
        flip_y = rng.random() < 0.5
        if flip_x:
            x = np.flip(x, axis=2)
            occupancy_target = np.flip(occupancy_target, axis=2)
            occupancy_mask = np.flip(occupancy_mask, axis=2)
            value_target = np.flip(value_target, axis=2)
            value_mask = np.flip(value_mask, axis=2)
            points[:, 0] = unet_pilot.CANVAS_SIZE - 1 - points[:, 0]
        if flip_y:
            x = np.flip(x, axis=1)
            occupancy_target = np.flip(occupancy_target, axis=1)
            occupancy_mask = np.flip(occupancy_mask, axis=1)
            value_target = np.flip(value_target, axis=1)
            value_mask = np.flip(value_mask, axis=1)
            points[:, 1] = unet_pilot.CANVAS_SIZE - 1 - points[:, 1]

    return {
        "x": np.ascontiguousarray(x),
        "occupancy_target": np.ascontiguousarray(occupancy_target),
        "occupancy_mask": np.ascontiguousarray(occupancy_mask),
        "value_target": np.ascontiguousarray(value_target),
        "value_mask": np.ascontiguousarray(value_mask),
        "branch_points": np.ascontiguousarray(points),
        "branch_mask": np.ascontiguousarray(branch_mask),
        "branch_costs": np.ascontiguousarray(branch_costs),
        "branch_features": np.ascontiguousarray(branch_features),
    }


class PlannerDataset(Dataset):
    def __init__(
        self,
        snapshots: Sequence[dict[str, Any]],
        branch_data: Sequence[dict[str, Any]],
        seed: int,
        augment: bool,
    ) -> None:
        self.snapshots = list(snapshots)
        self.branch_data = list(branch_data)
        self.seed = seed
        self.augment = augment

    def __len__(self) -> int:
        return len(self.snapshots)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = random.Random(self.seed * 100003 + index)
        tensors = multitask_tensors(
            self.snapshots[index],
            self.branch_data[index],
            rng if self.augment else None,
        )
        return {key: torch.from_numpy(value) for key, value in tensors.items()}


class TinyUNetMulti(nn.Module):
    def __init__(self, base_channels: int = 16) -> None:
        super().__init__()
        self.enc1 = unet_pilot.ConvBlock(3, base_channels)
        self.enc2 = unet_pilot.ConvBlock(base_channels, base_channels * 2)
        self.enc3 = unet_pilot.ConvBlock(base_channels * 2, base_channels * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(
            base_channels * 4, base_channels * 2, 2, stride=2
        )
        self.dec2 = unet_pilot.ConvBlock(
            base_channels * 4, base_channels * 2
        )
        self.up1 = nn.ConvTranspose2d(
            base_channels * 2, base_channels, 2, stride=2
        )
        self.dec1 = unet_pilot.ConvBlock(
            base_channels * 2, base_channels
        )
        self.occ_head = nn.Conv2d(base_channels, 1, 1)
        self.value_head = nn.Conv2d(base_channels, 1, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(e3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.occ_head(d1), self.value_head(d1)


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def planner_loss(
    occ_logits: torch.Tensor,
    value_logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    rank_temperature: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    occ_loss = masked_mean(
        nn.functional.binary_cross_entropy_with_logits(
            occ_logits,
            batch["occupancy_target"],
            reduction="none",
        ),
        batch["occupancy_mask"],
    )
    value_prediction = torch.nn.functional.softplus(value_logits)
    value_loss = masked_mean(
        nn.functional.smooth_l1_loss(
            value_prediction,
            batch["value_target"],
            reduction="none",
        ),
        batch["value_mask"],
    )

    points = batch["branch_points"].long()
    batch_index = torch.arange(points.shape[0])[:, None]
    predicted_costs = value_prediction[
        batch_index, 0, points[:, :, 1], points[:, :, 0]
    ]
    branch_mask = batch["branch_mask"]
    target_costs = batch["branch_costs"]
    branch_counts = branch_mask.sum(dim=1)
    ranking_rows = branch_counts >= 2
    if ranking_rows.any():
        masked_target = target_costs.masked_fill(branch_mask < 0.5, 1e9)
        best_index = masked_target.argmin(dim=1)
        target_probability = torch.nn.functional.one_hot(
            best_index, num_classes=target_costs.shape[1]
        ).to(target_costs.dtype)
        predicted_scores = -predicted_costs / rank_temperature
        predicted_scores = predicted_scores.masked_fill(
            branch_mask < 0.5, -1e9
        )
        log_probability = torch.log_softmax(predicted_scores, dim=1)
        hard_ranking_loss = -(
            target_probability * log_probability
        ).sum(dim=1)
        hard_ranking_loss = hard_ranking_loss[ranking_rows].mean()
        cost_difference = target_costs[:, :, None] - target_costs[:, None, :]
        valid_pair = (
            (branch_mask[:, :, None] > 0.5)
            & (branch_mask[:, None, :] > 0.5)
            & (cost_difference < -0.02)
        )
        predicted_difference = (
            predicted_costs[:, :, None] - predicted_costs[:, None, :]
        )
        pairwise = torch.relu(0.05 + predicted_difference)
        pairwise_loss = (
            pairwise[valid_pair].mean()
            if valid_pair.any()
            else torch.zeros((), dtype=occ_logits.dtype)
        )
        ranking_loss = hard_ranking_loss + 0.5 * pairwise_loss
        cost_loss = masked_mean(
            torch.abs(predicted_costs - target_costs), branch_mask
        )
    else:
        ranking_loss = torch.zeros((), dtype=occ_logits.dtype)
        cost_loss = torch.zeros((), dtype=occ_logits.dtype)

    total = occ_loss + 0.6 * value_loss + 1.0 * ranking_loss + 0.5 * cost_loss
    return total, {
        "occupancy": occ_loss,
        "value": value_loss,
        "ranking": ranking_loss,
        "branch_cost": cost_loss,
    }


def train_planner_model(
    snapshots: Sequence[dict[str, Any]],
    branch_data: Sequence[dict[str, Any]],
    seed: int,
    epochs: int,
) -> tuple[TinyUNetMulti, list[dict[str, Any]]]:
    rng = random.Random(seed)
    bootstrap_indices = [
        rng.randrange(len(snapshots)) for _ in range(len(snapshots))
    ]
    bootstrap = [snapshots[index] for index in bootstrap_indices]
    bootstrap_branch_data = [
        branch_data[index] for index in bootstrap_indices
    ]
    dataset = PlannerDataset(
        bootstrap,
        bootstrap_branch_data,
        seed=seed,
        augment=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    model = TinyUNetMulti(base_channels=16)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=8e-4, weight_decay=2e-4
    )
    history: list[dict[str, Any]] = []
    for epoch in range(epochs):
        model.train()
        aggregates: dict[str, list[float]] = {
            "total": [],
            "occupancy": [],
            "value": [],
            "ranking": [],
            "branch_cost": [],
        }
        for batch in loader:
            occ_logits, value_logits = model(batch["x"])
            loss, parts = planner_loss(
                occ_logits, value_logits, batch
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            aggregates["total"].append(float(loss.detach()))
            for key, value in parts.items():
                aggregates[key].append(float(value.detach()))
        if (epoch + 1) % 10 == 0 or epoch == 0:
            row = {
                "epoch": epoch + 1,
                **{
                    key: mean(values)
                    for key, values in aggregates.items()
                },
            }
            history.append(row)
            print(
                f"planner_seed={seed} epoch={epoch + 1}/{epochs} "
                f"loss={row['total']:.5f} occ={row['occupancy']:.5f} "
                f"value={row['value']:.5f} rank={row['ranking']:.5f}",
                flush=True,
            )
    model.eval()
    return model, history


class PlannerPredictor:
    threshold = 0.5

    def __init__(self, model: TinyUNetMulti) -> None:
        self.model = model
        self.model.eval()

    def outputs(
        self, env: v5.FixedBenchmarkEnv
    ) -> tuple[np.ndarray, np.ndarray]:
        snapshot = {
            "height": env.height,
            "width": env.width,
            "grid": env.grid,
            "explored": sorted(env.explored_cells),
            "goal": [env.goal[0], env.goal[1]],
        }
        x, _, _ = unet_pilot.canvas_inputs(snapshot)
        with torch.no_grad():
            occ_logits, value_logits = self.model(
                torch.from_numpy(x[None, ...])
            )
            probability = torch.sigmoid(occ_logits)[0, 0].numpy()
            value_ratio = torch.nn.functional.softplus(
                value_logits
            )[0, 0].numpy()
        probability = probability[: env.height, : env.width].astype(
            np.float64, copy=True
        )
        value = (
            value_ratio[: env.height, : env.width].astype(
                np.float64, copy=True
            )
            * VALUE_SCALE
        )
        for x_cell, y_cell in env.explored_cells:
            probability[y_cell, x_cell] = (
                0.0 if env.is_free(x_cell, y_cell) else 1.0
            )
        return probability, value


def evaluate_planner_value(
    snapshot: dict[str, Any],
    predictors: Sequence[PlannerPredictor],
    variance_weight: float,
) -> list[dict[str, Any]]:
    env = pilot.restore_env(snapshot)
    branches = pilot.build_branches(env)
    if len(branches) < 2:
        return []
    true_dist = pilot.true_distance_from_goal(env)
    if not any(branch["entry"] in true_dist for branch in branches):
        return []
    true_costs = [
        branch["path_len"] + true_dist.get(branch["entry"], 1e8)
        for branch in branches
    ]
    best_cost = min(true_costs)
    best_index = pilot.choose_index(true_costs)
    second_cost = min(
        cost
        for index, cost in enumerate(true_costs)
        if index != best_index
    )
    outputs = [predictor.outputs(env) for predictor in predictors]
    occupancy_maps = [output[0] for output in outputs]
    value_maps = [output[1] for output in outputs]

    branch_costs = []
    for branch in branches:
        bx, by = branch["entry"]
        costs = [
            branch["path_len"] + float(value[by, bx])
            for value in value_maps
        ]
        branch_costs.append(costs)

    method_costs: dict[str, list[float]] = {
        "planner_single_value": [costs[0] for costs in branch_costs],
        "planner_ensemble_mean_value": [
            mean(costs) for costs in branch_costs
        ],
        "planner_ensemble_median_value": [
            float(np.median(costs)) for costs in branch_costs
        ],
        "planner_ensemble_mean_plus_std_value": [
            mean(costs) + variance_weight * float(np.std(costs))
            for costs in branch_costs
        ],
    }
    metrics = pilot.unseen_metrics(
        env, np.mean(occupancy_maps, axis=0)
    )
    rows = []
    model_choices = [
        pilot.choose_index(
            [
                branches[branch_index]["path_len"]
                + float(value_maps[model_index][branches[branch_index]["entry"][1], branches[branch_index]["entry"][0]])
                for branch_index in range(len(branches))
            ]
        )
        for model_index in range(len(value_maps))
    ]
    for method, scores in method_costs.items():
        selected = pilot.choose_index(scores)
        selected_cost = true_costs[selected]
        regret = selected_cost - best_cost
        rows.append(
            {
                "map_id": snapshot["map_id"],
                "episode": snapshot["episode"],
                "step": snapshot["step"],
                "method": method,
                "branch_count": len(branches),
                "selected_entry": branches[selected]["entry"],
                "true_cost": selected_cost,
                "best_true_cost": best_cost,
                "best_second_gap": second_cost - best_cost,
                "top1_correct": int(abs(regret) < 1e-9),
                "regret": regret,
                "regret_clipped": min(regret, 50.0),
                "ensemble_top1_agreement": float(
                    sum(choice == selected for choice in model_choices)
                    / len(model_choices)
                ),
                **metrics,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--train-episodes", type=int, default=2)
    parser.add_argument("--test-episodes", type=int, default=2)
    parser.add_argument("--variance-weight", type=float, default=2.0)
    parser.add_argument(
        "--baseline-models",
        default="results/unet_pilot_v2_fair/models",
    )
    parser.add_argument(
        "--logistic-models",
        default="results/unet_pilot_v2_fair/models/logistic_ensemble.json",
    )
    parser.add_argument("--out", default="results/planner_loss_pilot_v1")
    args = parser.parse_args()

    train_specs = unet_pilot.build_train_specs()
    test_specs = pilot.build_test_specs()
    train_snapshots = pilot.generate_snapshots(
        train_specs,
        episodes_per_map=args.train_episodes,
        seed_base=73001,
        checkpoints=(6, 12, 20),
    )
    test_snapshots = pilot.generate_snapshots(
        test_specs,
        episodes_per_map=args.test_episodes,
        seed_base=88001,
        checkpoints=(7, 14, 21),
    )
    print(
        f"train_snapshots={len(train_snapshots)} "
        f"test_snapshots={len(test_snapshots)}",
        flush=True,
    )
    train_branch_data = [
        branch_targets(snapshot) for snapshot in train_snapshots
    ]
    multi_branch_count = sum(
        len(data["branches"]) >= 2 for data in train_branch_data
    )
    print(
        f"train_multi_branch_snapshots={multi_branch_count}/"
        f"{len(train_snapshots)}",
        flush=True,
    )

    out_dir = (Path(__file__).parent / args.out).resolve()
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    planner_models = []
    planners = []
    histories = []
    for index in range(args.models):
        model, history = train_planner_model(
            train_snapshots,
            train_branch_data,
            seed=2101 + index * 101,
            epochs=args.epochs,
        )
        planner_models.append(model)
        planners.append(PlannerPredictor(model))
        histories.append({"seed": 2101 + index * 101, "history": history})
        torch.save(
            model.state_dict(), model_dir / f"planner_unet_{index:02d}.pt"
        )
    (model_dir / "training_history.json").write_text(
        json.dumps(histories, indent=2), encoding="utf-8"
    )

    baseline_dir = (Path(__file__).parent / args.baseline_models).resolve()
    occupancy_predictors = []
    for index in range(args.models):
        model = unet_pilot.TinyUNet(base_channels=16)
        model.load_state_dict(
            torch.load(
                baseline_dir / f"unet_{index:02d}.pt",
                map_location="cpu",
            )
        )
        occupancy_predictors.append(unet_pilot.TorchMapPredictor(model))

    logistic_models = json.loads(
        (Path(__file__).parent / args.logistic_models)
        .resolve()
        .read_text(encoding="utf-8")
    )
    logistic_predictors = [
        pilot.LogisticMapPredictor(model) for model in logistic_models
    ]

    rows: list[dict[str, Any]] = []
    for index, snapshot in enumerate(test_snapshots):
        rows.extend(
            pilot.evaluate_snapshot(
                snapshot,
                logistic_predictors,
                args.variance_weight,
                predictor_label="logistic",
                method_prefix="logistic_",
            )
        )
        rows.extend(
            pilot.evaluate_snapshot(
                snapshot,
                occupancy_predictors,
                args.variance_weight,
                predictor_label="unet_occ",
                method_prefix="occ_",
            )
        )
        rows.extend(
            evaluate_planner_value(
                snapshot, planners, args.variance_weight
            )
        )
        if (index + 1) % 10 == 0:
            print(
                f"evaluated_snapshots={index + 1}/{len(test_snapshots)}",
                flush=True,
            )

    if not rows:
        raise RuntimeError("No snapshot produced valid branch decisions")
    summary = pilot.summarize(rows)
    pilot.write_outputs(
        out_dir,
        rows,
        summary,
        {
            "train_snapshots": len(train_snapshots),
            "test_snapshots": len(test_snapshots),
            "models": args.models,
            "epochs": args.epochs,
            "variance_weight": args.variance_weight,
            "parameter_count_per_model": sum(
                parameter.numel()
                for parameter in planner_models[0].parameters()
            ),
            "note": (
                "Planner-aligned U-Net with occupancy and cost-to-go heads, "
                "trained with branch ranking and cost losses."
            ),
        },
    )
    for row in summary:
        accuracy = (
            f"{row['unseen_cell_accuracy']:.4f}"
            if row["unseen_cell_accuracy"] is not None
            else "n/a"
        )
        print(
            f"{row['method']}: acc={accuracy} "
            f"top1={row['branch_top1_accuracy']:.4f} "
            f"regret={row['mean_regret']:.3f}"
        )
    print(f"results={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
