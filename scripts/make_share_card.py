from __future__ import annotations

import csv
import os
from pathlib import Path

from dotenv import load_dotenv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
import torch
from torch import Tensor
from torchvision import datasets, transforms

from haar_bias_dit.edge_bias import EdgeBiasBuilder
from haar_bias_dit.wavelet import HaarDWT2D

BG = "#FAF9F6"
INK = "#1F2937"
MUTED = "#525B6B"
BORDER = "#DDD9D0"
SAGE = "#2E6347"
OCHRE = "#8A5A1E"
BLUE = "#36517D"
PLUM = "#504078"

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "DejaVu Sans"


def _load_digit7(data_dir: Path) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    ds = datasets.MNIST(root=str(data_dir), train=False, download=False, transform=tf)
    sample = next(img.unsqueeze(0) for img, label in ds if label == 7)
    with torch.no_grad():
        ll, lh, hl, hh = HaarDWT2D()(sample)
        edge_map = EdgeBiasBuilder().compute_edge_map(lh, hl, hh)
    return sample, ll, lh, hl, hh, edge_map


def _load_alpha_means(output_dir: Path) -> dict[str, list[float]]:
    mapping = {
        "decay (1.0 → 0.1)": "mnist_cpu_haar_bias",
        "const = 0.5": "mnist_cpu_haar_bias_alpha05",
        "const = 0.0": "mnist_cpu_haar_bias_alpha00",
    }
    result: dict[str, list[float]] = {}
    for label, run_name in mapping.items():
        path = output_dir / run_name / "alpha_trajectory.csv"
        with path.open("r", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if int(r["epoch"]) == 10]
        result[label] = [
            sum(float(r["alpha"]) for r in rows if int(r["loop"]) == loop) / 4.0
            for loop in range(1, 7)
        ]
    return result


def _read_csv_map(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return {r["experiment"]: r for r in csv.DictReader(f)}


def _load_summary_rows(output_dir: Path) -> list[dict[str, str]]:
    s5 = _read_csv_map(output_dir / "archive_5ep" / "experiments_summary.csv")
    s10 = _read_csv_map(output_dir / "experiments_summary.csv")
    specs = [
        ("Baseline ViT (6 unique layers)", "mnist_cpu_baseline", "304.9K (1.0×)", "#FFFFFF"),
        ("Haar-Looped ViT (α ≡ 0)", "mnist_cpu_haar_looped", "55.4K (5.5× ↓)", "#FFFFFF"),
        ("Haar-Bias ViT (decay 1.0→0.1)", "mnist_cpu_haar_bias", "55.4K (5.5× ↓)", "#EFF6F1"),
        ("Haar-Bias ViT (const = 0.5) ★", "mnist_cpu_haar_bias_alpha05", "55.4K (5.5× ↓)", "#FAF3E6"),
        ("Haar-Bias ViT (const = 0.0)", "mnist_cpu_haar_bias_alpha00", "55.4K (5.5× ↓)", "#FFFFFF"),
    ]
    rows: list[dict[str, str]] = []
    for name, key, params_txt, bg in specs:
        r10 = s10[key]
        ep5 = f"{float(s5[key]['test_acc']):.2f}%" if key in s5 else "—"
        rows.append({
            "name": name, "params": params_txt, "bg": bg,
            "ep5": ep5,
            "val10": f"{float(r10['best_val_acc']):.2f}%",
            "test10": f"{float(r10['test_acc']):.2f}%",
            "loss10": f"{float(r10['test_loss']):.4f}",
        })
    return rows


def _rounded_box(
    fig: Figure, x: float, y: float, w: float, h: float, fc: str, ec: str,
    lw: float = 1.2, r: float = 0.012, zorder: int = 0,
) -> None:
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, transform=fig.transFigure,
        clip_on=False, zorder=zorder,
    )
    fig.add_artist(patch)


def _draw_header(fig: Figure) -> None:
    _rounded_box(fig, 0.032, 0.962, 0.936, 0.006, BLUE, BLUE, lw=0, r=0.003)
    fig.text(0.034, 0.922, "Haar-Bias-DiT: Wavelet Priors in a Looped Transformer",
             fontsize=20.5, fontweight="bold", color=INK)
    fig.text(0.034, 0.892,
             "5.5× fewer parameters  ·  Deterministic 2D Haar DWT  ·  Progressive Edge-Affinity Attention Bias",
             fontsize=11.0, color=MUTED)
    _rounded_box(fig, 0.722, 0.903, 0.246, 0.036, "#F2F0EB", BORDER, lw=1.0, r=0.018)
    fig.text(0.845, 0.921, "github.com/wajihullahbaig/haar-bias-dist",
             ha="center", va="center", fontsize=8.8, color="#374151", family="monospace")


def _draw_haar_strip(
    fig: Figure, tensors: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
) -> None:
    fig.text(0.034, 0.845, "1. What 2D Haar Filters Do  (0 Trainable Params  ·  4× Area Reduction on MNIST Digit 7)",
             fontsize=12.0, fontweight="bold", color=INK)
    _rounded_box(fig, 0.032, 0.618, 0.936, 0.214, "#F5F4F0", BORDER, lw=1.0, r=0.012)

    img = tensors[0].detach().cpu()[0, 0].numpy()
    img = (img - img.min()) / max(float(img.max() - img.min()), 1e-6)
    bands = [t.detach().cpu()[0, 0].numpy() for t in tensors[1:5]]
    edge = tensors[5].detach().cpu()[0, 0].numpy()
    d_abs = max(float(max(abs(b.min()), abs(b.max()))) for b in bands[1:]) or 1.0

    specs = [
        ("Input (28×28)", "raw pixels", img, "gray", 0.0, 1.0),
        ("LL · Approx", "→ Transformer core", bands[0], "gray", None, None),
        ("LH · Horiz Edges", "top/bottom diff", bands[1], "RdBu_r", -d_abs, d_abs),
        ("HL · Vert Edges", "left/right diff", bands[2], "RdBu_r", -d_abs, d_abs),
        ("HH · Corners / Diag", "cross-diag diff", bands[3], "RdBu_r", -d_abs, d_abs),
        ("Edge Strength E", "builds bias B", edge, "YlOrBr", 0.0, None),
    ]
    left, width, gap = 0.050, 0.138, 0.015
    for idx, (title, sub, data, cmap, vmin, vmax) in enumerate(specs):
        ax = fig.add_axes([left + idx * (width + gap), 0.658, width, 0.145], zorder=2)
        ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9.6, fontweight="bold", color=INK, pad=6)
        ax.set_xlabel(sub, fontsize=8.4, color=MUTED, labelpad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(1.0)
    fig.text(0.500, 0.629,
             "Orthonormal 2×2 filters (exact inverse < 10⁻⁶)  ·  Detail bands (LH, HL, HH) bypass attention via tiny 2-layer DWConv residual",
             ha="center", va="center", fontsize=8.9, color=MUTED)


def _draw_innovation_band(fig: Figure, alpha_means: dict[str, list[float]]) -> None:
    fig.text(0.034, 0.580, "2. Core Innovation: Progressive Edge-Biased Looped Attention",
             fontsize=12.0, fontweight="bold", color=INK)
    # Left: STIX math equation card
    _rounded_box(fig, 0.032, 0.340, 0.518, 0.226, "#FFFDF8", "#C9A978", lw=1.3, r=0.012)
    fig.text(0.291, 0.535, "Weight-Tied Shared Block  (K = 6 loops,  nₕ = 4 heads)",
             ha="center", fontsize=10.8, fontweight="bold", color=OCHRE)
    eq = r"$\mathrm{Attn}_{\ell, h}\!\left(Z^{(\ell-1)}\right) = \mathrm{softmax}\!\left(\frac{Q_h K_h^\top}{\sqrt{d_h}} + \alpha_{\ell, h}\,\mathcal{B}\right) V_h$"
    fig.text(0.291, 0.464, eq, ha="center", va="center", fontsize=16.5, color=INK)
    fig.text(0.291, 0.398,
             r"Contrast bias:  $\mathcal{B}_{ij} = -|e_i - e_j| \:\in\: [-5, 0]$   (0 learnable params)",
             ha="center", fontsize=10.5, color="#374151")
    fig.text(0.291, 0.362,
             r"Only  +24 learnable floats  ($\alpha_{\ell, h}$)  turn shared weights into a coarse-to-fine solver",
             ha="center", fontsize=9.3, color=MUTED)

    # Right: Real Epoch-10 mean alpha plot
    _rounded_box(fig, 0.568, 0.340, 0.400, 0.226, "#FFFFFF", BORDER, lw=1.1, r=0.012)
    ax = fig.add_axes([0.625, 0.405, 0.326, 0.128], zorder=2)
    loops = [1, 2, 3, 4, 5, 6]
    styles = [
        ("decay (1.0 → 0.1)", PLUM, "o"),
        ("const = 0.5", OCHRE, "s"),
        ("const = 0.0", SAGE, "^"),
    ]
    for label, color, marker in styles:
        ax.plot(loops, alpha_means[label], color=color, marker=marker, linewidth=2.0, markersize=5.5, label=label)
    ax.axhline(0.0, color="#9CA3AF", linestyle="--", linewidth=0.9)
    ax.set_title(r"Learned Mean $\alpha_\ell$ at Epoch 10 (Self-Organized)", fontsize=9.5, fontweight="bold", color=INK, pad=5)
    ax.set_xlabel(r"Loop Step  $\ell$", fontsize=8.8, color=MUTED, labelpad=2)
    ax.set_ylabel(r"Mean $\alpha_\ell$", fontsize=8.8, color=MUTED)
    ax.set_xticks(loops)
    ax.tick_params(labelsize=8.0, colors=MUTED)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, frameon=True, facecolor="#FAF9F6", edgecolor=BORDER, loc="upper right")
    fig.text(0.768, 0.350, "Early > Late emerges even starting from 0.0 init!",
             ha="center", fontsize=8.5, fontweight="bold", color=SAGE)


def _draw_metrics_band(fig: Figure, rows: list[dict[str, str]]) -> None:
    fig.text(0.034, 0.304, "3. Benchmark Results  —  MNIST CPU, 3-Way Split (54k / 6k / 10k), 7×7 = 49 Iso-Token",
             fontsize=12.0, fontweight="bold", color=INK)
    _rounded_box(fig, 0.032, 0.068, 0.936, 0.224, "#FFFFFF", BORDER, lw=1.1, r=0.012)

    cols = [
        ("Model", 0.048, "left"),
        ("Params  ↓", 0.382, "center"),
        ("5-Ep Test Acc  ↑", 0.525, "center"),
        ("10-Ep Val Acc  ↑", 0.662, "center"),
        ("10-Ep Test Acc  ↑", 0.798, "center"),
        ("10-Ep Test Loss  ↓", 0.916, "center"),
    ]
    _rounded_box(fig, 0.033, 0.250, 0.934, 0.041, "#F2F0EB", BORDER, lw=0.7, r=0.006, zorder=1)
    for label, cx, align in cols:
        fig.text(cx, 0.270, label, ha=align, va="center", fontsize=9.6, fontweight="bold", color=INK)

    row_h = 0.030
    y_top = 0.225
    for idx, row in enumerate(rows):
        y = y_top - idx * row_h
        if row["bg"] != "#FFFFFF":
            _rounded_box(fig, 0.036, y - 0.013, 0.928, row_h - 0.003, row["bg"], "none", lw=0, r=0.004, zorder=1)
        vals = [row["name"], row["params"], row["ep5"], row["val10"], row["test10"], row["loss10"]]
        for col_i, (val, (_, cx, align)) in enumerate(zip(vals, cols)):
            bold = (idx in {0, 3} and col_i in {0, 3, 4, 5}) or (idx == 2 and col_i == 2) or (col_i == 1 and idx >= 1)
            color = SAGE if (col_i == 1 and idx >= 1) else (OCHRE if idx == 3 and col_i == 0 else INK)
            fig.text(cx, y, val, ha=align, va="center", fontsize=9.2,
                     fontweight="bold" if bold else "normal", color=color, zorder=3)
        if idx < len(rows) - 1:
            fig.add_artist(plt.Line2D([0.040, 0.960], [y - 0.015, y - 0.015],
                                      transform=fig.transFigure, color="#ECE8E0", linewidth=0.8, zorder=2))

    fig.text(0.500, 0.080,
             "★ Top 55K model: 97.22% Test Acc (0.0882 loss)   ·   +0.69% early lift & −19.3% test loss from +24 floats (5-ep)   ·   ↑ higher is better   ↓ lower is better",
             ha="center", va="center", fontsize=8.8, fontweight="bold", color=BLUE, zorder=3)


def _draw_footer(fig: Figure) -> None:
    fig.text(0.500, 0.034,
             "PyTorch  ·  YAML CPU/GPU Configs  ·  Clean Eval Transforms on Val (No Augmentation Leakage)  ·  Untouched Held-Out Test Split",
             ha="center", va="center", fontsize=8.6, color="#6B7280")


def main() -> None:
    load_dotenv()
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = Path(os.getenv("DATA_DIR", str(repo_root / "data")))
    fig = plt.figure(figsize=(14.0, 11.6), facecolor=BG)
    _draw_header(fig)
    _draw_haar_strip(fig, _load_digit7(data_dir))
    _draw_innovation_band(fig, _load_alpha_means(repo_root / "outputs"))
    _draw_metrics_band(fig, _load_summary_rows(repo_root / "outputs"))
    _draw_footer(fig)

    png_path = repo_root / "docs" / "haar_bias_share_card.png"
    jpg_path = repo_root / "docs" / "haar_bias_share_card.jpg"
    fig.savefig(png_path, format="png", dpi=150, facecolor=BG)
    fig.savefig(jpg_path, format="jpeg", dpi=125, facecolor=BG, pil_kwargs={"quality": 93})
    plt.close(fig)
    print(f"Saved {png_path} and {jpg_path}")


if __name__ == "__main__":
    main()
