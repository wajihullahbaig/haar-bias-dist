from __future__ import annotations

import argparse
from pathlib import Path

import torch
from dotenv import load_dotenv
from torch.utils.data import DataLoader

from haar_bias_dit.config import load_config, resolve_device
from haar_bias_dit.data import build_dataloaders
from haar_bias_dit.edge_bias import EdgeBiasBuilder
from haar_bias_dit.plotting import save_edge_bias_jpeg, save_haar_subbands_jpeg
from haar_bias_dit.wavelet import HaarDWT2D


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize Haar sub-bands, edge map E, and bias row.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    parser.add_argument("--output", type=Path, default=None, help="Output JPEG path for bias row.")
    parser.add_argument("--subbands-output", type=Path, default=None, help="Optional 6-panel Haar JPEG.")
    parser.add_argument("--target-label", type=int, default=None, help="Pick first sample matching label.")
    parser.add_argument("--synthetic", action="store_true", help="Use a synthetic square image.")
    return parser.parse_args()


def _synthetic_sample(channels: int, size: int) -> torch.Tensor:
    img = torch.zeros(1, channels, size, size)
    start = size // 4
    end = size - start
    img[:, :, start:end, start:end] = 1.0
    return img


def _pick_sample(
    loader: DataLoader[tuple[torch.Tensor, int]],
    target_label: int | None,
) -> torch.Tensor:
    for images, labels in loader:
        if target_label is None:
            return images[:1]
        matches = (labels == target_label).nonzero(as_tuple=True)[0]
        if len(matches) > 0:
            return images[matches[0] : matches[0] + 1]
    raise ValueError(f"No sample found with label={target_label}")


def main() -> None:
    load_dotenv()
    args = parse_args()
    cfg = load_config(args.config)
    device = resolve_device(cfg.experiment.device)

    if args.synthetic:
        sample = _synthetic_sample(cfg.data.in_channels, cfg.data.image_size).to(device)
    else:
        _, val_loader, test_loader = build_dataloaders(cfg.data, device, cfg.experiment.seed)
        loader = test_loader if args.target_label is not None else val_loader
        sample = _pick_sample(loader, args.target_label).to(device)

    grid_h = (cfg.data.image_size // (2 ** cfg.model.dwt_levels)) // cfg.model.patch_size
    bias_cfg = cfg.model.bias
    dwt = HaarDWT2D().to(device)
    builder = EdgeBiasBuilder(
        mode=bias_cfg.mode, pool=bias_cfg.pool, gamma=bias_cfg.gamma,
        clamp_min=bias_cfg.clamp_min, clamp_max=bias_cfg.clamp_max, normalize=bias_cfg.normalize,
    ).to(device)
    with torch.no_grad():
        ll, lh, hl, hh = dwt(sample)
        for _ in range(cfg.model.dwt_levels - 1):
            ll, lh, hl, hh = dwt(ll)
        edge_map, bias = builder(lh, hl, hh, grid_h, grid_h)

    out_path = args.output or (Path(cfg.experiment.output_dir) / cfg.experiment.name / "edge_bias_sanity.jpg")
    save_edge_bias_jpeg(sample, edge_map, bias, grid_h, grid_h, out_path)
    print(f"Saved edge-bias visualization to {out_path}")
    if args.subbands_output is not None:
        h, w = cfg.data.image_size, cfg.data.image_size
        label_note = f"MNIST Digit {args.target_label} " if args.target_label is not None else ""
        title = f"2D Haar DWT Sub-Bands on {label_note}({h}×{w} → {h // 2}×{w // 2})"
        save_haar_subbands_jpeg(sample, ll, lh, hl, hh, edge_map, args.subbands_output, title=title)
        print(f"Saved Haar sub-bands visualization to {args.subbands_output}")


if __name__ == "__main__":
    main()
