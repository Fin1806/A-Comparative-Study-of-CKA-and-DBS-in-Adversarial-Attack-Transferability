from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

logger = logging.getLogger(__name__)


def set_global_seeds(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA) for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str | Path = "configs/config.yaml") -> dict:
    """Load the master YAML config.  Imported by every script."""
    import yaml
    with open(config_path, "r") as fh:
        return yaml.safe_load(fh)


def extract_train_archive(dataset_root: str | Path) -> Path:
    """
    Extract train.7z → <dataset_root>/train/ if the folder does not exist.
    Uses py7zr (pip install py7zr) — no system 7-Zip required.
    Returns the path to the extracted train/ directory.
    """
    dataset_root = Path(dataset_root)
    train_dir = dataset_root / "train"
    archive = dataset_root / "train.7z"

    if train_dir.exists() and any(train_dir.iterdir()):
        logger.info("train/ already extracted at %s — skipping.", train_dir)
        return train_dir

    if not archive.exists():
        raise FileNotFoundError(
            f"train.7z not found at {archive}. "
            "Place the Kaggle CIFAR-10 archive in the dataset root."
        )

    logger.info("Extracting %s → %s …", archive, train_dir)
    try:
        import py7zr
    except ImportError as exc:
        raise ImportError(
            "py7zr is required to extract train.7z. "
            "Install it with: pip install py7zr"
        ) from exc

    train_dir.mkdir(parents=True, exist_ok=True)
    with py7zr.SevenZipFile(archive, mode="r") as z:
        z.extractall(path=dataset_root)

    extracted = list(train_dir.glob("*.png"))
    logger.info("Extracted %d PNG images to %s.", len(extracted), train_dir)
    return train_dir


# Official CIFAR-10 label order (must match torchvision)
CIFAR10_CLASSES: list[str] = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
LABEL_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CIFAR10_CLASSES)}


class CIFARTrainDataset(Dataset):
    """
    Loads CIFAR-10 training images from the extracted Kaggle train/ directory.

    Directory layout expected:
        train/
            1.png, 2.png, …, 50000.png

    Labels sourced from trainLabels.csv:
        id,label
        1,frog
        2,truck
        …
    """

    def __init__(
        self,
        images_dir: str | Path,
        labels_csv: str | Path,
        transform: transforms.Compose | None = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.transform = transform

        df = pd.read_csv(labels_csv)
        self.samples: list[tuple[Path, int]] = [
            (self.images_dir / f"{row['id']}.png", LABEL_TO_IDX[row["label"]])
            for _, row in df.iterrows()
        ]
        logger.info(
            "CIFARTrainDataset: %d samples loaded from %s",
            len(self.samples), images_dir,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def build_train_transform(mean: list[float], std: list[float]) -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def build_eval_transform(mean: list[float], std: list[float]) -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def get_train_loader(cfg: dict) -> DataLoader:
    """
    Build a DataLoader over the local Kaggle train/ folder.
    Extracts train.7z automatically on first run.
    """
    paths = cfg["paths"]
    data_cfg = cfg["data"]
    seed = cfg["seed"]

    train_dir = extract_train_archive(paths["dataset_root"])

    transform = build_train_transform(data_cfg["mean"], data_cfg["std"])
    dataset = CIFARTrainDataset(
        images_dir=train_dir,
        labels_csv=paths["train_labels_csv"],
        transform=transform,
    )

    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=data_cfg["train_batch_size"],
        shuffle=True,
        num_workers=data_cfg["num_workers"],
        pin_memory=data_cfg["pin_memory"],
        generator=g,
    )


def get_test_loader(cfg: dict) -> DataLoader:
    """
    Build a DataLoader over the official 10 000-image torchvision CIFAR-10 test split.
    Downloads automatically if not cached.
    """
    paths = cfg["paths"]
    data_cfg = cfg["data"]

    transform = build_eval_transform(data_cfg["mean"], data_cfg["std"])
    dataset = datasets.CIFAR10(
        root=paths["torchvision_data_root"],
        train=False,
        download=True,
        transform=transform,
    )
    logger.info("torchvision test set: %d images", len(dataset))

    return DataLoader(
        dataset,
        batch_size=data_cfg["eval_batch_size"],
        shuffle=False,
        num_workers=data_cfg["num_workers"],
        pin_memory=data_cfg["pin_memory"],
    )


def build_probe_set(
    cfg: dict,
) -> Tuple[Subset, list[int], DataLoader]:
    """
    Create the fixed 1 000-image probe set used for CKA, DBS and ASR.

    Returns
    -------
    probe_subset : torch.utils.data.Subset
        Wraps the full torchvision test dataset; indices are probe_indices.
    probe_indices : list[int]
        The 1 000 integer indices into the full test set (reproducible).
    probe_loader : DataLoader
        A DataLoader over probe_subset with shuffle=False.

    Design: indices are 0–999 after seeding — straightforward, cheap, and
    deterministic regardless of Python / NumPy version because we use
    torch.Generator rather than global numpy state.
    """
    paths = cfg["paths"]
    data_cfg = cfg["data"]
    probe_size = data_cfg["probe_size"]
    probe_seed = data_cfg["probe_seed"]

    transform = build_eval_transform(data_cfg["mean"], data_cfg["std"])
    full_test = datasets.CIFAR10(
        root=paths["torchvision_data_root"],
        train=False,
        download=True,
        transform=transform,
    )

    rng = torch.Generator()
    rng.manual_seed(probe_seed)
    perm = torch.randperm(len(full_test), generator=rng).tolist()
    probe_indices: list[int] = perm[:probe_size]

    probe_subset = Subset(full_test, probe_indices)
    probe_loader = DataLoader(
        probe_subset,
        batch_size=data_cfg["eval_batch_size"],
        shuffle=False,
        num_workers=data_cfg["num_workers"],
        pin_memory=data_cfg["pin_memory"],
    )

    logger.info(
        "Probe set built: %d images (seed=%d, first_idx=%d, last_idx=%d)",
        len(probe_indices), probe_seed, probe_indices[0], probe_indices[-1],
    )
    return probe_subset, probe_indices, probe_loader


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(Path(__file__).parent.parent / "configs" / "config.yaml")
    set_global_seeds(cfg["seed"])

    subset, indices, loader = build_probe_set(cfg)
    logger.info("Probe size      : %d", len(subset))
    logger.info("First 5 indices : %s", indices[:5])

    imgs, labels = next(iter(loader))
    logger.info("Batch shape     : %s", imgs.shape)
    logger.info("Label sample    : %s", labels[:10].tolist())

    _, indices2, _ = build_probe_set(cfg)
    assert indices == indices2, "Probe set is NOT deterministic!"
    logger.info("Determinism check: PASSED")
    sys.exit(0)
