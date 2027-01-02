from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from haar_bias_dit.config import DataConfig


def _build_transforms(dataset_name: str, image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    if dataset_name == "mnist":
        tf = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,)),
            ]
        )
        return tf, tf
    mean_std = {
        "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        "stl10": ((0.4467, 0.4398, 0.4066), (0.2603, 0.2566, 0.2713)),
    }
    if dataset_name not in mean_std:
        raise ValueError(f"Unsupported dataset '{dataset_name}', expected mnist, cifar10, cifar100, or stl10")
    mean, std = mean_std[dataset_name]
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return train_tf, val_tf


def _load_split(
    dataset_name: str,
    root: str,
    train: bool,
    transform: transforms.Compose,
) -> Dataset[tuple[torch.Tensor, int]]:
    if dataset_name == "stl10":
        return datasets.STL10(root=root, split="train" if train else "test", download=True, transform=transform)
    registry = {
        "mnist": datasets.MNIST,
        "cifar10": datasets.CIFAR10,
        "cifar100": datasets.CIFAR100,
    }
    cls = registry[dataset_name]
    return cls(root=root, train=train, download=True, transform=transform)


def _maybe_subset(
    dataset: Dataset[tuple[torch.Tensor, int]],
    limit: int | None,
    seed: int,
) -> Dataset[tuple[torch.Tensor, int]]:
    if limit is None or limit >= len(dataset):  # type: ignore[arg-type]
        return dataset
    gen = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=gen)[:limit].tolist()  # type: ignore[arg-type]
    return Subset(dataset, indices)


def _split_train_val(
    train_full: Dataset[tuple[torch.Tensor, int]],
    val_full: Dataset[tuple[torch.Tensor, int]],
    val_fraction: float,
    seed: int,
) -> tuple[Subset[tuple[torch.Tensor, int]], Subset[tuple[torch.Tensor, int]]]:
    total = len(train_full)  # type: ignore[arg-type]
    val_len = max(1, int(round(total * val_fraction)))
    if val_len >= total:
        raise ValueError(f"val_fraction={val_fraction} leaves no training samples (total={total})")
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(total, generator=gen).tolist()
    # Separate dataset instances ensure val uses clean eval transforms without augmentations.
    return Subset(train_full, perm[val_len:]), Subset(val_full, perm[:val_len])


def _make_loader(
    dataset: Dataset[tuple[torch.Tensor, int]],
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader[tuple[torch.Tensor, int]]:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def build_dataloaders(
    cfg: DataConfig,
    device: torch.device,
    seed: int,
) -> tuple[
    DataLoader[tuple[torch.Tensor, int]],
    DataLoader[tuple[torch.Tensor, int]],
    DataLoader[tuple[torch.Tensor, int]],
]:
    dataset_name = cfg.dataset.lower()
    train_tf, val_tf = _build_transforms(dataset_name, cfg.image_size)
    train_full = _load_split(dataset_name, cfg.data_dir, True, train_tf)
    val_full = _load_split(dataset_name, cfg.data_dir, True, val_tf)
    train_raw, val_raw = _split_train_val(train_full, val_full, cfg.val_fraction, seed)
    test_raw = _load_split(dataset_name, cfg.data_dir, False, val_tf)
    train_ds = _maybe_subset(train_raw, cfg.train_subset, seed)
    val_ds = _maybe_subset(val_raw, cfg.val_subset, seed + 1)
    test_ds = _maybe_subset(test_raw, cfg.test_subset, seed + 2)
    pin = device.type == "cuda"
    return (
        _make_loader(train_ds, cfg.batch_size, True, cfg.num_workers, pin),
        _make_loader(val_ds, cfg.batch_size, False, cfg.num_workers, pin),
        _make_loader(test_ds, cfg.batch_size, False, cfg.num_workers, pin),
    )
