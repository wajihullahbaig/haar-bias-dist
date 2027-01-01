from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from haar_bias_dit.config import load_config
from haar_bias_dit.train import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a haar-bias-dit YAML experiment.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override.")
    parser.add_argument("--device", type=str, default=None, help="Optional device override.")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.device is not None:
        cfg.experiment.device = args.device
    run_experiment(cfg)


if __name__ == "__main__":
    main()
