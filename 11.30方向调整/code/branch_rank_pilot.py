from __future__ import annotations

import argparse
import json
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
import planner_loss_pilot as planner
import mapgpt_v5 as v5


class BranchDataset(Dataset):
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
        tensors = planner.multitask_tensors(
            self.snapshots[index],
            self.branch_data[index],
            rng if self.augment else None,
        )
        return {
            key: torch.from_numpy(value)
            for key, value in tensors.items()
            if key
            in {
                "x",
                "occupancy_target",
                "occupancy_mask",
                "branch_points",
                "branch_mask",
                "branch_costs",
                "branch_features",
            }
        }


class TinyUNetBranchRanker(nn.Module):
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
        self.branch_head = nn.Sequential(
            nn.Linear(base_channels + 5, 48),
            nn.SiLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(48, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        branch_points: torch.Tensor,
        branch_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(e3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        occ_logits = self.occ_head(d1)
        batch_index = torch.arange(d1.shape[0])[:, None]
        features = d1[
            batch_index,
            :,
            branch_points[:, :, 1],
            branch_points[:, :, 0],
        ]
        features = torch.cat([features, branch_features], dim=-1)
        branch_cost = torch.nn.functional.softplus(
            self.branch_head(features).squeeze(-1)
        )
        return occ_logits, branch_cost


def branch_ranking_loss(
    occupancy_logits: torch.Tensor,
    predicted_costs: torch.Tensor,
    batch: dict[str, torch.Tensor],
    temperature: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    occupancy_loss = planner.masked_mean(
        nn.functional.binary_cross_entropy_with_logits(
            occupancy_logits,
            batch["occupancy_target"],
            reduction="none",
        ),
        batch["occupancy_mask"],
    )
    mask = batch["branch_mask"]
    target_costs = batch["branch_costs"]
    cost_loss = planner.masked_mean(
        nn.functional.smooth_l1_loss(
            predicted_costs, target_costs, reduction="none"
        ),
        mask,
    )
    branch_counts = mask.sum(dim=1)
    ranking_rows = branch_counts >= 2
    if ranking_rows.any():
        masked_target = target_costs.masked_fill(mask < 0.5, 1e9)
        best_index = masked_target.argmin(dim=1)
        target_probability = torch.nn.functional.one_hot(
            best_index, num_classes=target_costs.shape[1]
        ).to(target_costs.dtype)
        predicted_logits = (-predicted_costs / temperature).masked_fill(
            mask < 0.5, -1e9
        )
        log_probability = torch.log_softmax(predicted_logits, dim=1)
        hard_ranking_loss = -(
            target_probability * log_probability
        ).sum(dim=1)
        hard_ranking_loss = hard_ranking_loss[ranking_rows].mean()

        cost_difference = target_costs[:, :, None] - target_costs[:, None, :]
        valid_pair = (
            (mask[:, :, None] > 0.5)
            & (mask[:, None, :] > 0.5)
            & (cost_difference < -0.02)
        )
        predicted_difference = (
            predicted_costs[:, :, None] - predicted_costs[:, None, :]
        )
        pairwise = torch.relu(0.05 + predicted_difference)
        pairwise_loss = (
            pairwise[valid_pair].mean()
            if valid_pair.any()
            else torch.zeros((), dtype=occupancy_logits.dtype)
        )
        ranking_loss = hard_ranking_loss + 0.5 * pairwise_loss
    else:
        ranking_loss = torch.zeros((), dtype=occupancy_logits.dtype)
    total = occupancy_loss + 0.5 * cost_loss + 1.0 * ranking_loss
    return total, {
        "occupancy": occupancy_loss,
        "branch_cost": cost_loss,
        "ranking": ranking_loss,
    }


def train_model(
    snapshots: Sequence[dict[str, Any]],
    branch_data: Sequence[dict[str, Any]],
    seed: int,
    epochs: int,
) -> tuple[TinyUNetBranchRanker, list[dict[str, float]]]:
    rng = random.Random(seed)
    indices = [rng.randrange(len(snapshots)) for _ in snapshots]
    bootstrap = [snapshots[index] for index in indices]
    bootstrap_branch = [branch_data[index] for index in indices]
    dataset = BranchDataset(
        bootstrap,
        bootstrap_branch,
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
    model = TinyUNetBranchRanker(base_channels=16)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=8e-4, weight_decay=2e-4
    )
    history: list[dict[str, float]] = []
    for epoch in range(epochs):
        model.train()
        sums = {"total": [], "occupancy": [], "branch_cost": [], "ranking": []}
        for batch in loader:
            occupancy_logits, predicted_costs = model(
                batch["x"],
                batch["branch_points"].long(),
                batch["branch_features"],
            )
            loss, parts = branch_ranking_loss(
                occupancy_logits, predicted_costs, batch
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            sums["total"].append(float(loss.detach()))
            for key, value in parts.items():
                sums[key].append(float(value.detach()))
        if (epoch + 1) % 10 == 0 or epoch == 0:
            row = {
                "epoch": epoch + 1,
                **{key: mean(value) for key, value in sums.items()},
            }
            history.append(row)
            print(
                f"rank_seed={seed} epoch={epoch + 1}/{epochs} "
                f"loss={row['total']:.5f} occ={row['occupancy']:.5f} "
                f"cost={row['branch_cost']:.5f} rank={row['ranking']:.5f}",
                flush=True,
            )
    model.eval()
    return model, history


class BranchRankPredictor:
    threshold = 0.5

    def __init__(self, model: TinyUNetBranchRanker) -> None:
        self.model = model
        self.model.eval()

    def outputs(
        self,
        env: v5.FixedBenchmarkEnv,
        branches: Sequence[dict[str, Any]],
    ) -> tuple[np.ndarray, np.ndarray]:
        snapshot = {
            "height": env.height,
            "width": env.width,
            "grid": env.grid,
            "explored": sorted(env.explored_cells),
            "goal": [env.goal[0], env.goal[1]],
        }
        x, _, _ = unet_pilot.canvas_inputs(snapshot)
        points = np.zeros((1, planner.MAX_BRANCHES, 2), dtype=np.int64)
        branch_features = np.zeros(
            (1, planner.MAX_BRANCHES, 5), dtype=np.float32
        )
        for index, branch in enumerate(branches[: planner.MAX_BRANCHES]):
            points[0, index] = branch["entry"]
            branch_features[0, index] = np.asarray(
                branch.get("features", [0.0] * 5), dtype=np.float32
            )
        with torch.no_grad():
            occupancy_logits, branch_cost = self.model(
                torch.from_numpy(x[None, ...]),
                torch.from_numpy(points),
                torch.from_numpy(branch_features),
            )
            probability = torch.sigmoid(occupancy_logits)[0, 0].numpy()
        probability = probability[: env.height, : env.width].astype(
            np.float64, copy=True
        )
        for x_cell, y_cell in env.explored_cells:
            probability[y_cell, x_cell] = (
                0.0 if env.is_free(x_cell, y_cell) else 1.0
            )
        return probability, branch_cost[0, : len(branches)].numpy().copy()


def evaluate_branch_ranker(
    snapshot: dict[str, Any],
    predictors: Sequence[BranchRankPredictor],
    variance_weight: float,
) -> list[dict[str, Any]]:
    env = pilot.restore_env(snapshot)
    branches = planner.attach_branch_features(
        env, pilot.build_branches(env)
    )
    if len(branches) < 2:
        return []
    true_dist = pilot.true_distance_from_goal(env)
    finite = [
        branch["path_len"] + true_dist[branch["entry"]]
        for branch in branches
        if branch["entry"] in true_dist
    ]
    if not finite:
        return []
    cap = max(finite) + max(env.height, env.width)
    true_costs = [
        branch["path_len"] + true_dist.get(branch["entry"], cap)
        for branch in branches
    ]
    best_cost = min(true_costs)
    best_index = pilot.choose_index(true_costs)
    second_cost = min(
        cost
        for index, cost in enumerate(true_costs)
        if index != best_index
    )
    outputs = [predictor.outputs(env, branches) for predictor in predictors]
    probabilities = [output[0] for output in outputs]
    branch_scores = [output[1] for output in outputs]
    scores_by_branch = [
        [float(scores[branch_index]) for scores in branch_scores]
        for branch_index in range(len(branches))
    ]
    method_scores = {
        "branch_rank_single": [
            scores[0] for scores in scores_by_branch
        ],
        "branch_rank_ensemble_mean": [
            mean(scores) for scores in scores_by_branch
        ],
        "branch_rank_ensemble_median": [
            float(np.median(scores)) for scores in scores_by_branch
        ],
        "branch_rank_ensemble_mean_plus_std": [
            mean(scores) + variance_weight * float(np.std(scores))
            for scores in scores_by_branch
        ],
    }
    metrics = pilot.unseen_metrics(env, np.mean(probabilities, axis=0))
    rows = []
    model_choices_by_method = {
        "branch_rank_single": [0],
        "branch_rank_ensemble_mean": list(range(len(predictors))),
        "branch_rank_ensemble_median": list(range(len(predictors))),
        "branch_rank_ensemble_mean_plus_std": list(range(len(predictors))),
    }
    for method, scores in method_scores.items():
        selected = pilot.choose_index(scores)
        regret = true_costs[selected] - best_cost
        model_choices = [
            pilot.choose_index(
                [scores_by_branch[branch_index][model_index] for branch_index in range(len(branches))]
            )
            for model_index in model_choices_by_method[method]
        ]
        rows.append(
            {
                "map_id": snapshot["map_id"],
                "episode": snapshot["episode"],
                "step": snapshot["step"],
                "method": method,
                "branch_count": len(branches),
                "selected_entry": branches[selected]["entry"],
                "true_cost": true_costs[selected],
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
    parser.add_argument("--out", default="results/branch_rank_pilot_v1")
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
    train_branch_data = [
        planner.branch_targets(snapshot) for snapshot in train_snapshots
    ]
    print(
        f"train_snapshots={len(train_snapshots)} "
        f"multi_branch={sum(len(d['branches']) >= 2 for d in train_branch_data)} "
        f"test_snapshots={len(test_snapshots)}",
        flush=True,
    )

    out_dir = (Path(__file__).parent / args.out).resolve()
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    models = []
    predictors = []
    histories = []
    for index in range(args.models):
        seed = 3101 + index * 101
        model, history = train_model(
            train_snapshots,
            train_branch_data,
            seed=seed,
            epochs=args.epochs,
        )
        models.append(model)
        predictors.append(BranchRankPredictor(model))
        histories.append({"seed": seed, "history": history})
        torch.save(
            model.state_dict(),
            model_dir / f"branch_rank_{index:02d}.pt",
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
                weights_only=True,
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
            evaluate_branch_ranker(
                snapshot, predictors, args.variance_weight
            )
        )
        if (index + 1) % 10 == 0:
            print(
                f"evaluated_snapshots={index + 1}/{len(test_snapshots)}",
                flush=True,
            )
    if not rows:
        raise RuntimeError("No snapshot produced branch decisions")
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
                parameter.numel() for parameter in models[0].parameters()
            ),
            "note": (
                "Occupancy U-Net plus a branch-level cost-ranking head "
                "trained from frontier representatives."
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
