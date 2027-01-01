from __future__ import annotations

from dataclasses import dataclass, field
import logging
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from haar_bias_dit.config import RunConfig, resolve_device
from haar_bias_dit.data import build_dataloaders
from haar_bias_dit.logging_utils import CsvLogger, CsvRow, setup_logger
from haar_bias_dit.models import build_model
from haar_bias_dit.plotting import (
    format_duration,
    save_alpha_jpeg,
    save_metrics_jpeg,
    save_step_metrics_jpeg,
)
from haar_bias_dit.profiling import benchmark_inference, count_parameters

STEP_FIELDS = ["global_step", "epoch", "step", "train_loss", "train_acc", "lr", "elapsed_sec"]
METRIC_FIELDS = [
    "epoch",
    "train_loss",
    "train_acc",
    "val_loss",
    "val_acc",
    "lr",
    "epoch_sec",
    "total_train_sec",
    "infer_ms",
    "peak_vram_mb",
]
SUMMARY_FIELDS = [
    "experiment",
    "variant",
    "dataset",
    "device",
    "params",
    "epochs",
    "best_val_acc",
    "final_val_loss",
    "final_val_acc",
    "test_loss",
    "test_acc",
    "total_train_sec",
    "infer_ms",
    "peak_vram_mb",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class _StepTracker:
    csv_logger: CsvLogger
    plot_path: Path
    title: str
    plot_every_n_steps: int
    history: list[dict[str, float]] = field(default_factory=list)
    last_plot_step: int = 0
    run_start: float = field(default_factory=time.perf_counter)

    def elapsed(self) -> float:
        return time.perf_counter() - self.run_start

    def record(
        self, global_step: int, epoch: int, step: int, loss: float, acc: float, lr: float
    ) -> None:
        elapsed_sec = self.elapsed()
        row = {
            "global_step": float(global_step),
            "epoch": float(epoch),
            "step": float(step),
            "train_loss": loss,
            "train_acc": acc,
            "lr": lr,
            "elapsed_sec": elapsed_sec,
        }
        self.history.append(row)
        self.csv_logger.log_row(
            {"global_step": global_step, "epoch": epoch, "step": step,
             "train_loss": round(loss, 6), "train_acc": round(acc, 4),
             "lr": lr, "elapsed_sec": round(elapsed_sec, 2)}
        )
        if self.plot_every_n_steps > 0 and (global_step - self.last_plot_step) >= self.plot_every_n_steps:
            save_step_metrics_jpeg(self.history, self.plot_path, self.title)
            self.last_plot_step = global_step

    def flush_plot(self) -> None:
        if self.plot_every_n_steps > 0 and self.history:
            last_step = int(self.history[-1]["global_step"])
            if self.last_plot_step != last_step:
                save_step_metrics_jpeg(self.history, self.plot_path, self.title)
                self.last_plot_step = last_step


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[Tensor, int]],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    scaler: torch.amp.GradScaler,
    grad_clip: float,
    log_every_n_steps: int,
    logger: logging.Logger,
    epoch: int,
    step_tracker: _StepTracker | None = None,
    global_step_offset: int = 0,
) -> tuple[float, float]:
    model.train()
    total_loss, total_correct, total_seen = 0.0, 0, 0
    amp_enabled = use_amp and device.type == "cuda"
    for step, (images, targets) in enumerate(loader, start=1):
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets)
        scaler.scale(loss).backward()
        if grad_clip > 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=1) == targets).sum().item())
        total_seen += batch_size
        if log_every_n_steps > 0 and step % log_every_n_steps == 0:
            avg_loss, avg_acc = total_loss / total_seen, 100.0 * total_correct / total_seen
            elapsed_str = f" elapsed={format_duration(step_tracker.elapsed())}" if step_tracker is not None else ""
            logger.info("epoch=%d step=%d/%d loss=%.4f acc=%.2f%%%s", epoch, step, len(loader), avg_loss, avg_acc, elapsed_str)
            if step_tracker is not None:
                lr = float(optimizer.param_groups[0]["lr"])
                step_tracker.record(global_step_offset + step, epoch, step, avg_loss, avg_acc, lr)
    return total_loss / total_seen, 100.0 * total_correct / total_seen


def evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_correct += int((logits.argmax(dim=1) == targets).sum().item())
            total_seen += batch_size
    return total_loss / total_seen, 100.0 * total_correct / total_seen


def _log_alpha_rows(
    alpha_csv: CsvLogger,
    epoch: int,
    alpha_mat: list[list[float]],
) -> None:
    for loop_idx, head_vals in enumerate(alpha_mat, start=1):
        for head_idx, val in enumerate(head_vals):
            alpha_csv.log_row(
                {"epoch": epoch, "loop": loop_idx, "head": head_idx, "alpha": round(val, 6)}
            )


def _emit_periodic_outputs(
    cfg: RunConfig,
    run_dir: Path,
    epoch: int,
    history: list[dict[str, float]],
    alpha_history: list[tuple[int, list[list[float]]]],
    model: nn.Module,
    summary_row: CsvRow,
) -> None:
    title = f"{cfg.experiment.name} ({cfg.model.variant})"
    save_metrics_jpeg(history, run_dir / "metrics_overview.jpg", title)
    snapshots = run_dir / "snapshots"
    save_metrics_jpeg(history, snapshots / f"epoch_{epoch:03d}_metrics.jpg", f"{title} - Epoch {epoch}")
    if alpha_history:
        save_alpha_jpeg(alpha_history, run_dir / "alpha_trajectory.jpg", f"{title} - Alpha")
        save_alpha_jpeg(
            alpha_history,
            snapshots / f"epoch_{epoch:03d}_alpha.jpg",
            f"{title} - Alpha (Epoch {epoch})",
        )
    summary_path = run_dir / "summary.csv"
    if summary_path.exists():
        summary_path.unlink()
    CsvLogger(summary_path, SUMMARY_FIELDS).log_row(summary_row)
    if cfg.train.save_checkpoints:
        ckpt_dir = run_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_dir / f"epoch_{epoch:03d}.pt")


def _build_summary(
    cfg: RunConfig,
    device: torch.device,
    params: int,
    epoch: int,
    best_acc: float,
    val_loss: float,
    val_acc: float,
    infer_ms: float,
    peak_vram_mb: float,
    total_train_sec: float,
    test_loss: float | None = None,
    test_acc: float | None = None,
) -> CsvRow:
    return {
        "experiment": cfg.experiment.name,
        "variant": cfg.model.variant,
        "dataset": cfg.data.dataset,
        "device": str(device),
        "params": params,
        "epochs": epoch,
        "best_val_acc": round(best_acc, 4),
        "final_val_loss": round(val_loss, 6),
        "final_val_acc": round(val_acc, 4),
        "test_loss": round(test_loss, 6) if test_loss is not None else "",
        "test_acc": round(test_acc, 4) if test_acc is not None else "",
        "total_train_sec": round(total_train_sec, 2),
        "infer_ms": round(infer_ms, 4),
        "peak_vram_mb": round(peak_vram_mb, 3),
    }


def _clone_state(model: nn.Module) -> dict[str, Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _finalize_test_eval(
    cfg: RunConfig,
    run_dir: Path,
    output_root: Path,
    model: nn.Module,
    best_state: dict[str, Tensor] | None,
    test_loader: DataLoader[tuple[Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
    summary_row: CsvRow,
    best_val_acc: float,
    logger: logging.Logger,
) -> CsvRow:
    if best_state is not None:
        model.load_state_dict(best_state)
        if cfg.train.save_checkpoints:
            ckpt_dir = run_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, ckpt_dir / "best_model.pt")
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    summary_row = {**summary_row, "test_loss": round(test_loss, 6), "test_acc": round(test_acc, 4)}
    summary_path = run_dir / "summary.csv"
    if summary_path.exists():
        summary_path.unlink()
    CsvLogger(summary_path, SUMMARY_FIELDS).log_row(summary_row)
    CsvLogger(output_root / "experiments_summary.csv", SUMMARY_FIELDS).log_row(summary_row)
    logger.info("Final test (best val_acc=%.2f%%): test_loss=%.4f test_acc=%.2f%%", best_val_acc, test_loss, test_acc)
    return summary_row


def _execute_epoch(
    cfg: RunConfig,
    model: nn.Module,
    train_loader: DataLoader[tuple[Tensor, int]],
    val_loader: DataLoader[tuple[Tensor, int]],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    sample_batch: Tensor,
    logger: logging.Logger,
    epoch: int,
    step_tracker: _StepTracker,
) -> tuple[dict[str, float], list[list[float]] | None]:
    t0 = time.perf_counter()
    tr_loss, tr_acc = train_one_epoch(
        model, train_loader, optimizer, criterion, device, cfg.train.use_amp,
        scaler, cfg.train.grad_clip, cfg.train.log_every_n_steps, logger, epoch,
        step_tracker=step_tracker, global_step_offset=(epoch - 1) * len(train_loader),
    )
    step_tracker.flush_plot()
    val_loss, val_acc = evaluate(model, val_loader, criterion, device)
    epoch_sec = time.perf_counter() - t0
    total_train_sec = step_tracker.elapsed()
    infer_ms, peak_vram_mb = benchmark_inference(
        model, sample_batch, device, cfg.train.bench_warmup, cfg.train.bench_iters
    )
    lr = float(optimizer.param_groups[0]["lr"])
    row = {
        "epoch": float(epoch),
        "train_loss": tr_loss,
        "train_acc": tr_acc,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "lr": lr,
        "epoch_sec": epoch_sec,
        "total_train_sec": total_train_sec,
        "infer_ms": infer_ms,
        "peak_vram_mb": peak_vram_mb,
    }
    logger.info(
        "epoch=%d/%d train_loss=%.4f train_acc=%.2f%% val_loss=%.4f val_acc=%.2f%% "
        "sec=%.2f total=%s infer_ms=%.3f vram_mb=%.1f",
        epoch, cfg.train.epochs, tr_loss, tr_acc, val_loss, val_acc,
        epoch_sec, format_duration(total_train_sec), infer_ms, peak_vram_mb,
    )
    return row, model.alpha_matrix()


def _init_run_io(
    cfg: RunConfig,
) -> tuple[Path, Path, logging.Logger, CsvLogger, CsvLogger, _StepTracker]:
    output_root = Path(cfg.experiment.output_dir)
    run_dir = output_root / cfg.experiment.name
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(cfg.experiment.name, run_dir / "train.log")
    metrics_csv = CsvLogger(run_dir / "metrics.csv", METRIC_FIELDS)
    alpha_csv = CsvLogger(run_dir / "alpha_trajectory.csv", ["epoch", "loop", "head", "alpha"])
    step_tracker = _StepTracker(
        CsvLogger(run_dir / "step_metrics.csv", STEP_FIELDS),
        run_dir / "step_metrics.jpg",
        f"{cfg.experiment.name} ({cfg.model.variant})",
        cfg.train.plot_every_n_steps,
    )
    return output_root, run_dir, logger, metrics_csv, alpha_csv, step_tracker


def run_experiment(cfg: RunConfig) -> CsvRow:
    set_seed(cfg.experiment.seed)
    device = resolve_device(cfg.experiment.device)
    output_root, run_dir, logger, metrics_csv, alpha_csv, step_tracker = _init_run_io(cfg)
    train_loader, val_loader, test_loader = build_dataloaders(cfg.data, device, cfg.experiment.seed)
    model = build_model(cfg.model, cfg.data).to(device)
    params = count_parameters(model)
    logger.info("variant=%s device=%s params=%d", cfg.model.variant, device, params)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.train.use_amp and device.type == "cuda")
    sample_batch = next(iter(val_loader))[0]
    history: list[dict[str, float]] = []
    alpha_history: list[tuple[int, list[list[float]]]] = []
    best_val_acc, best_state, summary_row = 0.0, None, {}
    step_tracker.run_start = time.perf_counter()

    for epoch in range(1, cfg.train.epochs + 1):
        row, alpha_mat = _execute_epoch(
            cfg, model, train_loader, val_loader, optimizer, criterion, scaler,
            device, sample_batch, logger, epoch, step_tracker,
        )
        history.append(row)
        metrics_csv.log_row({k: round(v, 6) if k != "epoch" else int(v) for k, v in row.items()})
        if alpha_mat is not None:
            alpha_history.append((epoch, alpha_mat))
            _log_alpha_rows(alpha_csv, epoch, alpha_mat)
        if best_state is None or row["val_acc"] > best_val_acc:
            best_val_acc = row["val_acc"]
            best_state = _clone_state(model)
        summary_row = _build_summary(
            cfg, device, params, epoch, best_val_acc, row["val_loss"],
            row["val_acc"], row["infer_ms"], row["peak_vram_mb"], row["total_train_sec"],
        )
        if epoch % cfg.train.output_every_n_epochs == 0 or epoch == cfg.train.epochs:
            _emit_periodic_outputs(cfg, run_dir, epoch, history, alpha_history, model, summary_row)

    summary_row = _finalize_test_eval(
        cfg, run_dir, output_root, model, best_state, test_loader, criterion, device, summary_row, best_val_acc, logger
    )
    total_sec = float(summary_row["total_train_sec"])
    logger.info("Finished run '%s' in %s (%.1fs) -> %s", cfg.experiment.name, format_duration(total_sec), total_sec, run_dir)
    return summary_row
