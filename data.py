import hashlib
import math
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class PansharpeningDataset(Dataset):
    """Load WV3-style gt/lms/pan arrays from an H5 file."""

    REQUIRED_KEYS = ("gt", "lms", "pan")

    def __init__(
        self, file_path: str | Path, scale: float = 2047.0, *, indices: Sequence[int] | None = None,
    ) -> None:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"dataset not found: {path}")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("dataset scale must be a finite positive number")

        with h5py.File(path, "r") as dataset:
            count = self.validate_structure(dataset)
            self.indices = tuple(range(count)) if indices is None else tuple(sorted(indices))
            if not self.indices or self.indices[0] < 0 or self.indices[-1] >= count:
                raise ValueError("dataset indices must identify a nonempty subset of valid samples")
            if len(set(self.indices)) != len(self.indices):
                raise ValueError("dataset indices must be unique")
            selection = slice(None) if indices is None else list(self.indices)
            self.gt = self._load(dataset["gt"], scale, selection)
            self.lms = self._load(dataset["lms"], scale, selection)
            self.pan = self._load(dataset["pan"], scale, selection)

    @classmethod
    def validate_structure(cls, dataset: h5py.File) -> int:
        missing = [key for key in cls.REQUIRED_KEYS if key not in dataset]
        if missing:
            raise KeyError(f"missing H5 datasets: {missing}")
        for key in cls.REQUIRED_KEYS:
            entry = dataset[key]
            if not isinstance(entry, h5py.Dataset) or entry.ndim != 4 or min(entry.shape) < 1:
                raise ValueError(f"{key} must be a nonempty NCHW array")
        gt, lms, pan = (dataset[key] for key in cls.REQUIRED_KEYS)
        if gt.shape != lms.shape or pan.shape != (gt.shape[0], 1, *gt.shape[2:]):
            raise ValueError("gt, lms and pan must share sample and spatial dimensions; PAN must have one channel")
        return gt.shape[0]

    @staticmethod
    def _load(dataset: h5py.Dataset, scale: float, selection: slice | list[int]) -> torch.Tensor:
        array = np.asarray(dataset[selection], dtype=np.float32)
        if not np.isfinite(array).all():
            raise ValueError(f"nonfinite samples in {dataset.name}")
        array = np.clip(array, 0.0, scale) / scale
        return torch.from_numpy(array)

    def __len__(self) -> int:
        return len(self.gt)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        return self.lms[index], self.pan[index], self.gt[index]


def file_sha256(file_path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_h5(file_path: str | Path) -> dict:
    path = Path(file_path).resolve()
    with h5py.File(path, "r") as dataset:
        count = PansharpeningDataset.validate_structure(dataset)
        arrays = {
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in dataset.items()
            if isinstance(value, h5py.Dataset)
        }
        attribute_names = list(dataset.attrs)
    return {
        "path": str(path), "size_bytes": path.stat().st_size, "sha256": file_sha256(path),
        "sample_count": count, "arrays": arrays, "attribute_names": attribute_names,
    }


def subset_indices(count: int, requested: int | None, seed: int) -> list[int]:
    if requested is None:
        return list(range(count))
    if not 1 <= requested <= count:
        raise ValueError(f"sample count must be between 1 and {count}")
    return sorted(np.random.default_rng(seed).choice(count, size=requested, replace=False).tolist())
