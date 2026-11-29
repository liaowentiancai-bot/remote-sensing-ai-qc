import argparse
import json
import platform
import random
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import h5py
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import PansharpeningDataset, describe_h5, file_sha256, subset_indices
from model import GGPNet, GGPNetConfig
from model.inference import resolve_device


def gradient_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_x = prediction[..., :, 1:] - prediction[..., :, :-1]
    target_x = target[..., :, 1:] - target[..., :, :-1]
    pred_y = prediction[..., 1:, :] - prediction[..., :-1, :]
    target_y = target[..., 1:, :] - target[..., :-1, :]
    return nn.functional.l1_loss(pred_x, target_x) + nn.functional.l1_loss(
        pred_y,
        target_y,
    )


def run_epoch(
    model: GGPNet,
    loader: DataLoader,
    optimizer: Adam | None,
    device: torch.device,
    gradient_weight: float,
) -> float:
    training = optimizer is not None
    model.train(training)
    total = 0.0
    samples = 0

    with torch.set_grad_enabled(training):
        for lms, pan, target in tqdm(loader, leave=False):
            lms = lms.to(device)
            pan = pan.to(device)
            target = target.to(device)
            prediction = model(lms, pan)
            pixel = nn.functional.l1_loss(prediction, target)
            loss = pixel + gradient_weight * gradient_loss(prediction, target)

            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * lms.shape[0]
            samples += lms.shape[0]

    return total / samples


def training_splits(
    train_source: dict, valid_source: dict, train_limit: int | None, valid_limit: int | None, seed: int,
) -> tuple[list[int], list[int]]:
    if train_source["sha256"] != valid_source["sha256"]:
        return (
            subset_indices(train_source["sample_count"], train_limit, seed),
            subset_indices(valid_source["sample_count"], valid_limit, seed + 1),
        )
    if train_limit is None or valid_limit is None or min(train_limit, valid_limit) < 1:
        raise ValueError("a shared H5 requires explicit positive --train-samples and --valid-samples")
    if train_limit + valid_limit > train_source["sample_count"]:
        raise ValueError("training and validation sample counts exceed the shared H5")
    shuffled = np.random.default_rng(seed).permutation(train_source["sample_count"]).tolist()
    return sorted(shuffled[:train_limit]), sorted(shuffled[train_limit:train_limit + valid_limit])


def code_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            capture_output=True, check=True, text=True, timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def training_code_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    paths = ("train.py", "data.py", "model/network.py", "model/blocks.py", "model/inference.py")
    return {name: file_sha256(root / name) for name in paths}


def save_checkpoint(checkpoint: dict, path: Path) -> None:
    temporary = path.with_suffix(".pt.next")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--valid-file", required=True)
    parser.add_argument("--output-dir", default="outputs/wv3")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gradient-weight", type=float, default=0.1)
    parser.add_argument("--feature-channels", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--blocks-per-stage", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3047)
    parser.add_argument("--split-seed", type=int, default=3047)
    parser.add_argument("--train-samples", type=int)
    parser.add_argument("--valid-samples", type=int)
    parser.add_argument("--scale", type=float, default=2047.0)
    parser.add_argument("--guidance", choices=("sobel", "raw_pan"), default="sobel")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("epochs and batch size must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    train_source = describe_h5(args.train_file)
    valid_source = (
        train_source if Path(args.train_file).resolve() == Path(args.valid_file).resolve()
        else describe_h5(args.valid_file)
    )
    try:
        train_indices, valid_indices = training_splits(
            train_source, valid_source, args.train_samples, args.valid_samples, args.split_seed,
        )
    except ValueError as error:
        parser.error(str(error))
    config = GGPNetConfig(
        ms_channels=8,
        feature_channels=args.feature_channels,
        iterations=args.iterations,
        blocks_per_stage=args.blocks_per_stage,
        guidance=args.guidance,
    )
    model = GGPNet(config).to(device)

    train_loader = DataLoader(
        PansharpeningDataset(args.train_file, args.scale, indices=train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    valid_loader = DataLoader(
        PansharpeningDataset(args.valid_file, args.scale, indices=valid_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    split_manifest = {
        "train": {"source": train_source, "indices": train_indices},
        "validation": {"source": valid_source, "indices": valid_indices},
    }
    environment = {
        "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
        "h5py": h5py.__version__, "device": str(device), "cuda": torch.version.cuda,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "commit": code_commit(), "code_sha256": training_code_hashes(),
    }

    (output_dir / "config.json").write_text(
        json.dumps({**vars(args), "model": asdict(config), "environment": environment, "data": split_manifest}, indent=2),
        encoding="utf-8",
    )
    history_path = output_dir / "history.jsonl"
    history_path.write_text("", encoding="utf-8")

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            args.gradient_weight,
        )
        valid_loss = run_epoch(
            model,
            valid_loader,
            None,
            device,
            args.gradient_weight,
        )
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.6f} "
            f"valid_loss={valid_loss:.6f}", flush=True,
        )
        with history_path.open("a", encoding="utf-8") as history:
            history.write(json.dumps({"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss}) + "\n")
        checkpoint = {
            "epoch": epoch,
            "model_config": asdict(config),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "valid_loss": valid_loss,
            "scale": args.scale,
            "data": split_manifest,
        }
        save_checkpoint(checkpoint, output_dir / "latest.pt")
        if valid_loss < best_loss:
            best_loss = valid_loss
            save_checkpoint(checkpoint, output_dir / "best.pt")


if __name__ == "__main__":
    main()
