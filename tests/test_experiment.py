import csv
import json
import math
from argparse import Namespace
from dataclasses import asdict

import h5py
import numpy as np
import pytest
import torch
from PIL import Image

from data import PansharpeningDataset, describe_h5, subset_indices
from evaluate import compare_models, validate_holdout
from metrics import image_metrics
from model import GGPNet, GGPNetConfig
from train import training_splits


def create_h5(path, *, seed=11, count=4):
    rng = np.random.default_rng(seed)
    with h5py.File(path, "w") as output:
        output["gt"] = rng.integers(100, 1000, size=(count, 8, 8, 8), dtype=np.int32)
        output["lms"] = rng.integers(-100, 2200, size=(count, 8, 8, 8), dtype=np.int32)
        output["pan"] = rng.integers(100, 1000, size=(count, 1, 8, 8), dtype=np.int32)


def test_file_fingerprints_and_selected_sample_disjointness(tmp_path):
    data = tmp_path / "train.h5"
    create_h5(data)
    descriptor = describe_h5(data)
    assert descriptor["arrays"]["gt"]["shape"] == [4, 8, 8, 8]
    assert len(descriptor["sha256"]) == 64
    train, valid = training_splits(descriptor, descriptor, 3, 1, 3047)
    assert training_splits(descriptor, descriptor, 3, 1, 3047) == (train, valid)
    assert set(train).isdisjoint(valid) and set(train + valid) == set(range(4))
    assert subset_indices(4, 3, 3047) == subset_indices(4, 3, 3047)
    selected = PansharpeningDataset(data, indices=[3, 0])
    assert selected.indices == (0, 3)
    assert len(selected) == 2 and 0 <= selected.lms.min() <= selected.lms.max() <= 1
    with pytest.raises(ValueError, match="explicit positive"):
        training_splits(descriptor, descriptor, None, None, 3047)


def test_reference_metrics_and_invalid_holdout_overlap(tmp_path):
    reference = np.array([[[1.0]], [[0.0]]])
    orthogonal = np.array([[[0.0]], [[1.0]]])
    assert image_metrics(orthogonal, reference) == {"psnr": 0.0, "sam_deg": 90.0, "ergas": 25.0, "rmse": 1.0}
    exact = image_metrics(reference, reference)
    assert math.isinf(exact["psnr"]) and exact["sam_deg"] == exact["ergas"] == 0
    assert image_metrics(orthogonal, np.zeros_like(reference))["sam_deg"] is None

    source = tmp_path / "test.h5"
    create_h5(source)
    descriptor = describe_h5(source)
    metadata = {"scale": 2047, "data": {"validation": {"source": descriptor, "indices": [0, 1]}}}
    with pytest.raises(ValueError, match="overlaps checkpoint validation"):
        validate_holdout(metadata, descriptor, [1, 2], 2047)
    assert validate_holdout(metadata, descriptor, [2, 3], 2047)["validation"]["sample_count"] == 2
    with pytest.raises(ValueError, match="evaluation scale"):
        validate_holdout(metadata, descriptor, [2, 3], 256)


def test_heldout_comparison_artifacts(tmp_path):
    source = tmp_path / "holdout.h5"
    create_h5(source, count=3)
    checkpoint = tmp_path / "model.pt"
    model = GGPNet(GGPNetConfig(feature_channels=2, iterations=1, blocks_per_stage=1, guidance="raw_pan"))
    torch.save({"model_config": asdict(model.config), "model_state": model.state_dict(), "scale": 2047}, checkpoint)
    output = tmp_path / "reports"
    settings = Namespace(
        data_file=source, scale=2047, max_samples=None, subset_seed=3047, batch_size=2,
        ratio=4, preview_count=2, output_dir=output,
    )
    compare_models(settings, torch.device("cpu"), [("raw_pan", checkpoint)])
    summary = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert summary["sample_indices"] == [0, 1, 2] and summary["sample_count"] == 3
    assert len(summary["dataset"]["sha256"]) == 64
    assert set(summary["models"]) == {"lms", "raw_pan"}
    assert summary["models"]["raw_pan"]["model_config"]["guidance"] == "raw_pan"
    with (output / "metrics.csv").open(newline="", encoding="utf-8") as csv_file:
        assert len(list(csv.DictReader(csv_file))) == 6
    with np.load(output / "samples.npz", allow_pickle=False) as samples:
        assert samples["sample_indices"].tolist() == [0, 1]
        assert samples["raw_pan"].shape == (2, 8, 8, 8)
    with Image.open(output / "preview.png") as preview:
        preview.verify()
