from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import Tensor


def format_duration(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    if seconds < 3600.0:
        return f"{int(seconds // 60)}m {seconds % 60:04.1f}s"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    return f"{hours}h {minutes:02d}m {int(seconds % 60):02d}s"


def _save_jpeg(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    # Atomic swap prevents open image viewers from reading partial JPEGs during live refreshes.
    tmp_path = out_path.with_suffix(".tmp.jpg")
    fig.savefig(tmp_path, format="jpeg", dpi=150, pil_kwargs={"quality": 92})
    plt.close(fig)
    os.replace(tmp_path, out_path)


def save_step_metrics_jpeg(
    rows: list[dict[str, float]],
    out_path: Path,
    title: str,
) -> None:
    if not rows:
        return
    steps = [r["global_step"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    full_title = (
        f"{title}  |  Elapsed: {format_duration(rows[-1]['elapsed_sec'])}"
        if "elapsed_sec" in rows[-1]
        else title
    )
    fig.suptitle(full_title, fontsize=13)
    axes[0].plot(steps, [r["train_loss"] for r in rows], marker="o", linewidth=1.5)
    axes[0].set_title("Train Loss (Live)")
    axes[0].set_xlabel("Global Step")
    axes[0].grid(alpha=0.3)
    axes[1].plot(steps, [r["train_acc"] for r in rows], marker="o", color="tab:orange", linewidth=1.5)
    axes[1].set_title("Train Accuracy % (Live)")
    axes[1].set_xlabel("Global Step")
    axes[1].grid(alpha=0.3)
    _save_jpeg(fig, out_path)


def save_metrics_jpeg(
    rows: list[dict[str, float]],
    out_path: Path,
    title: str,
) -> None:
    epochs = [row["epoch"] for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    total_str = format_duration(rows[-1]["total_train_sec"]) if rows and "total_train_sec" in rows[-1] else None
    fig.suptitle(f"{title}  |  Total Train Time: {total_str}" if total_str else title, fontsize=13)

    axes[0, 0].plot(epochs, [r["train_loss"] for r in rows], marker="o", label="Train Loss")
    axes[0, 0].plot(epochs, [r["val_loss"] for r in rows], marker="s", label="Val Loss")
    axes[0, 0].set_title("Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].grid(alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, [r["train_acc"] for r in rows], marker="o", label="Train Acc (%)")
    axes[0, 1].plot(epochs, [r["val_acc"] for r in rows], marker="s", label="Val Acc (%)")
    axes[0, 1].set_title("Accuracy (%)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].grid(alpha=0.3)
    axes[0, 1].legend()

    ax_time = axes[1, 0]
    ax_time.plot(epochs, [r["epoch_sec"] for r in rows], marker="o", color="tab:blue", label="Epoch (s)")
    ax_time.set_xlabel("Epoch")
    ax_time.set_ylabel("Epoch Time (s)", color="tab:blue")
    ax_time.grid(alpha=0.3)
    ax_lat = ax_time.twinx()
    ax_lat.plot(epochs, [r["infer_ms"] for r in rows], marker="^", color="tab:orange", label="Infer (ms/batch)")
    ax_lat.set_ylabel("Infer Latency (ms/batch)", color="tab:orange")
    ax_time.set_title(f"Epoch Time (Total {total_str}) & Latency" if total_str else "Epoch Time & Inference Latency")

    ax_lr = axes[1, 1]
    ax_lr.plot(epochs, [r["lr"] for r in rows], marker="o", color="tab:green", label="LR")
    ax_lr.set_xlabel("Epoch")
    ax_lr.set_ylabel("Learning Rate", color="tab:green")
    ax_lr.grid(alpha=0.3)
    ax_mem = ax_lr.twinx()
    ax_mem.plot(epochs, [r["peak_vram_mb"] for r in rows], marker="s", color="tab:red", label="Peak VRAM (MB)")
    ax_mem.set_ylabel("Peak VRAM (MB)", color="tab:red")
    ax_lr.set_title("Learning Rate & Peak VRAM")

    _save_jpeg(fig, out_path)


def save_alpha_jpeg(
    alpha_history: list[tuple[int, list[list[float]]]],
    out_path: Path,
    title: str,
) -> None:
    if not alpha_history:
        return
    last_epoch, last_mat = alpha_history[-1]
    num_loops = len(last_mat)
    num_heads = len(last_mat[0])
    loop_ids = list(range(1, num_loops + 1))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(title, fontsize=13)

    for head_idx in range(num_heads):
        vals = [last_mat[l][head_idx] for l in range(num_loops)]
        axes[0].plot(loop_ids, vals, marker="o", alpha=0.7, label=f"Head {head_idx}")
    mean_last = [sum(last_mat[l]) / num_heads for l in range(num_loops)]
    axes[0].plot(loop_ids, mean_last, marker="s", color="black", linewidth=2, label="Mean")
    axes[0].axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_title(f"Alpha vs Loop Step (Epoch {last_epoch})")
    axes[0].set_xlabel("Loop Step l")
    axes[0].set_ylabel("alpha_{l,h}")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    epoch_ids = [ep for ep, _ in alpha_history]
    for l in range(num_loops):
        series = [sum(mat[l]) / len(mat[l]) for _, mat in alpha_history]
        axes[1].plot(epoch_ids, series, marker="o", label=f"Loop {l + 1}")
    axes[1].axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    axes[1].set_title("Mean Alpha Across Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean alpha_l")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    _save_jpeg(fig, out_path)


def save_edge_bias_jpeg(
    image: Tensor,
    edge_map: Tensor,
    bias: Tensor,
    grid_h: int,
    grid_w: int,
    out_path: Path,
) -> None:
    img = image.detach().cpu()
    if img.dim() == 4:
        img = img[0]
    img_np = img[0].numpy() if img.shape[0] == 1 else img.permute(1, 2, 0).numpy()
    img_min, img_max = float(img_np.min()), float(img_np.max())
    if img_max > img_min:
        img_np = (img_np - img_min) / (img_max - img_min)

    edge_np = edge_map.detach().cpu()[0, 0].numpy()
    pooled_edge = torch.nn.functional.adaptive_avg_pool2d(
        edge_map.detach().cpu()[:1], (grid_h, grid_w)
    ).flatten()
    query_idx = int(torch.argmax(pooled_edge).item())
    qy, qx = divmod(query_idx, grid_w)
    bias_row = bias.detach().cpu()[0, 0, query_idx].view(grid_h, grid_w).numpy()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img_np, cmap="gray" if img.shape[0] == 1 else None)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    im1 = axes[1].imshow(edge_np, cmap="magma")
    axes[1].set_title("Haar Edge Map E")
    axes[1].axis("off")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(bias_row, cmap="viridis")
    axes[2].scatter([qx], [qy], marker="+", s=120, color="red", linewidths=2)
    axes[2].set_title(f"Bias Row B[{query_idx}, :] ({grid_h}x{grid_w})")
    axes[2].axis("off")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    _save_jpeg(fig, out_path)


def save_haar_subbands_jpeg(
    image: Tensor,
    ll: Tensor,
    lh: Tensor,
    hl: Tensor,
    hh: Tensor,
    edge_map: Tensor,
    out_path: Path,
    title: str = "2D Haar DWT Sub-Bands (28×28 → 14×14)",
) -> None:
    img = image.detach().cpu()[0, 0].numpy()
    img_min, img_max = float(img.min()), float(img.max())
    if img_max > img_min:
        img = (img - img_min) / (img_max - img_min)

    bands = [t.detach().cpu()[0, 0].numpy() for t in (ll, lh, hl, hh)]
    edge_np = edge_map.detach().cpu()[0, 0].numpy()
    # Shared symmetric scale lets LH, HL, and HH magnitudes be compared directly.
    detail_abs = max(float(max(abs(b.min()), abs(b.max()))) for b in bands[1:]) or 1.0

    panels = [
        ("Input (28×28)", img, "gray", 0.0, 1.0),
        ("LL · Approx (14×14)", bands[0], "gray", None, None),
        ("LH · Horiz Edges", bands[1], "RdBu_r", -detail_abs, detail_abs),
        ("HL · Vert Edges", bands[2], "RdBu_r", -detail_abs, detail_abs),
        ("HH · Diag / Corners", bands[3], "RdBu_r", -detail_abs, detail_abs),
        ("Edge Strength E", edge_np, "YlOrBr", 0.0, None),
    ]
    fig, axes = plt.subplots(1, 6, figsize=(14.5, 3.1))
    fig.patch.set_facecolor("#FAF9F6")
    fig.suptitle(title, fontsize=12, fontweight="bold", color="#1F2937")
    for ax, (label, data, cmap, vmin, vmax) in zip(axes, panels):
        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(label, fontsize=9.5, color="#374151", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#CBD5E1")
            spine.set_linewidth(0.9)
        if cmap in {"RdBu_r", "YlOrBr"}:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    _save_jpeg(fig, out_path)
