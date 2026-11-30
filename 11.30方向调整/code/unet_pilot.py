from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import pilot
import benchmark_maps_v5 as maps_v5
import mapgpt_v5 as v5


CANVAS_SIZE = 32


def build_train_specs() -> list[dict[str, Any]]:
    specs = pilot.build_train_specs(count_per_family=3)
    families = ("office", "loop", "maze", "trap")
    for family_index, family in enumerate(families):
        for index in range(2):
            seed = 170001 + family_index * 13007 + index * 7919
            for attempt in range(40):
                try:
                    spec = maps_v5._make_spec(
                        family,
                        "hard",
                        800 + index,
                        seed + attempt * 3571,
                        25,
                    )
                except RuntimeError:
                    continue
                spec["id"] = f"pilot_unet_train25_{family}_{index + 1}"
                specs.append(spec)
                break
    return specs


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(1, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(1, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyUNet(nn.Module):
    def __init__(self, base_channels: int = 16) -> None:
        super().__init__()
        self.enc1 = ConvBlock(3, base_channels)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(
            base_channels * 4, base_channels * 2, 2, stride=2
        )
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(
            base_channels * 2, base_channels, 2, stride=2
        )
        self.dec1 = ConvBlock(base_channels * 2, base_channels)
        self.head = nn.Conv2d(base_channels, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(e3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def canvas_inputs(
    snapshot: dict[str, Any],
    rng: random.Random | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height = int(snapshot["height"])
    width = int(snapshot["width"])
    if height > CANVAS_SIZE or width > CANVAS_SIZE:
        raise ValueError("Pilot snapshot exceeds network canvas")
    explored = {tuple(cell) for cell in snapshot["explored"]}
    grid = np.asarray(snapshot["grid"], dtype=np.int16)
    obs = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.float32)
    known = np.zeros_like(obs)
    goal = np.zeros_like(obs)
    target = np.ones_like(obs)

    for y in range(height):
        for x in range(width):
            is_wall = int(grid[y, x]) != int(v5.d.FREE)
            target[y, x] = float(is_wall)
            if (x, y) in explored:
                known[y, x] = 1.0
                obs[y, x] = -1.0 if is_wall else 1.0
    gx, gy = snapshot["goal"]
    if 0 <= gx < width and 0 <= gy < height:
        goal[gy, gx] = 1.0

    stack = np.stack([obs, known, goal], axis=0)
    unknown_mask = (known < 0.5).astype(np.float32)
    if rng is not None:
        if rng.random() < 0.5:
            stack = np.flip(stack, axis=2)
            target = np.flip(target, axis=1)
            unknown_mask = np.flip(unknown_mask, axis=1)
        if rng.random() < 0.5:
            stack = np.flip(stack, axis=1)
            target = np.flip(target, axis=0)
            unknown_mask = np.flip(unknown_mask, axis=0)
        rotations = rng.randrange(4)
        if rotations:
            stack = np.rot90(stack, k=rotations, axes=(1, 2))
            target = np.rot90(target, k=rotations, axes=(0, 1))
            unknown_mask = np.rot90(unknown_mask, k=rotations, axes=(0, 1))
    return (
        np.ascontiguousarray(stack),
        np.ascontiguousarray(target[None, :, :]),
        np.ascontiguousarray(unknown_mask[None, :, :]),
    )


class SnapshotDataset(Dataset):
    def __init__(
        self,
        snapshots: Sequence[dict[str, Any]],
        seed: int,
        augment: bool,
    ) -> None:
        self.snapshots = list(snapshots)
        self.seed = seed
        self.augment = augment

    def __len__(self) -> int:
        return len(self.snapshots)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = random.Random(self.seed * 100003 + index)
        x, y, mask = canvas_inputs(
            self.snapshots[index], rng=rng if self.augment else None
        )
        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.from_numpy(mask),
        )


def train_one_model(
    snapshots: Sequence[dict[str, Any]],
    seed: int,
    epochs: int,
    augment: bool,
) -> TinyUNet:
    rng = random.Random(seed)
    bootstrap = [
        snapshots[rng.randrange(len(snapshots))] for _ in range(len(snapshots))
    ]
    dataset = SnapshotDataset(bootstrap, seed=seed, augment=augment)
    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    model = TinyUNet(base_channels=16)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=8e-4, weight_decay=2e-4
    )
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    model.train()
    for epoch in range(epochs):
        running = 0.0
        batches = 0
        for x, y, mask in loader:
            logits = model(x)
            losses = loss_fn(logits, y) * mask
            loss = losses.sum() / mask.sum().clamp_min(1.0)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.detach())
            batches += 1
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"model_seed={seed} epoch={epoch + 1}/{epochs} "
                f"loss={running / max(1, batches):.5f}",
                flush=True,
            )
    model.eval()
    return model


class TorchMapPredictor:
    threshold = 0.5

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.device = torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()

    def probabilities(self, env: v5.FixedBenchmarkEnv) -> np.ndarray:
        snapshot = {
            "height": env.height,
            "width": env.width,
            "grid": env.grid,
            "explored": sorted(env.explored_cells),
            "goal": [env.goal[0], env.goal[1]],
        }
        x, _, _ = canvas_inputs(snapshot)
        with torch.no_grad():
            logits = self.model(
                torch.from_numpy(x[None, ...]).to(self.device)
            )
            probability = torch.sigmoid(logits)[0, 0].cpu().numpy()
        result = probability[: env.height, : env.width].astype(
            np.float64, copy=True
        )
        for x_cell, y_cell in env.explored_cells:
            result[y_cell, x_cell] = (
                0.0 if env.is_free(x_cell, y_cell) else 1.0
            )
        return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--train-episodes", type=int, default=2)
    parser.add_argument("--test-episodes", type=int, default=2)
    parser.add_argument("--variance-weight", type=float, default=2.0)
    parser.add_argument("--out", default="results/unet_pilot_v1")
    args = parser.parse_args()

    train_specs = build_train_specs()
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
        f"train_maps={len(train_specs)} train_snapshots={len(train_snapshots)} "
        f"test_maps={len(test_specs)} test_snapshots={len(test_snapshots)}",
        flush=True,
    )

    out_dir = (Path(__file__).parent / args.out).resolve()
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    predictors: list[TorchMapPredictor] = []
    models: list[nn.Module] = []
    for model_index in range(args.models):
        model = train_one_model(
            train_snapshots,
            seed=1201 + model_index * 101,
            epochs=args.epochs,
            augment=True,
        )
        models.append(model)
        predictors.append(TorchMapPredictor(model))
        torch.save(model.state_dict(), model_dir / f"unet_{model_index:02d}.pt")

    logistic_models = pilot.train_ensemble(
        train_snapshots, model_count=args.models
    )
    logistic_predictors = [
        pilot.LogisticMapPredictor(model) for model in logistic_models
    ]
    (model_dir / "logistic_ensemble.json").write_text(
        json.dumps(logistic_models), encoding="utf-8"
    )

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
                predictors,
                args.variance_weight,
                predictor_label="unet",
                method_prefix="unet_",
            )
        )
        if (index + 1) % 10 == 0:
            print(
                f"evaluated_snapshots={index + 1}/{len(test_snapshots)}",
                flush=True,
            )
    if not rows:
        raise RuntimeError("No snapshot produced at least two valid branches")

    summary = pilot.summarize(rows)
    pilot.write_outputs(
        out_dir,
        rows,
        summary,
        {
            "train_maps": len(train_specs),
            "test_maps": len(test_specs),
            "train_snapshots": len(train_snapshots),
            "test_snapshots": len(test_snapshots),
            "models": args.models,
            "epochs": args.epochs,
            "variance_weight": args.variance_weight,
            "parameter_count_per_model": sum(
                parameter.numel() for parameter in models[0].parameters()
            ),
            "note": "Tiny U-Net ensemble zero-stage pilot on CPU.",
        },
    )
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
