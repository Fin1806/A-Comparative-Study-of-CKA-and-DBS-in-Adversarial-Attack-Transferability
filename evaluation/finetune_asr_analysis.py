from __future__ import annotations

import csv
import io
import logging
import os
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torchattacks
from torch.utils.data import DataLoader, Subset, TensorDataset
from tqdm import tqdm

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from cifar10_models.resnet import resnet34
from cifar10_models.vgg import vgg11_bn
from data.dataloader import build_probe_set, load_config, set_global_seeds
from similarity.cka import compute_cka_matrix
from similarity.dbs import bresenham_line, compute_dbs
from similarity.feature_extractor import FeatureExtractor
from utils.device import get_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("finetune_asr")

FT_MODEL_NAMES = ["vgg11_bn_ft", "resnet34_ft"]

FT_MODEL_DIR = {
    "vgg11_bn_ft":  ROOT / "fine_tune_models" / "VGG-11_finetuned",
    "resnet34_ft":  ROOT / "fine_tune_models" / "ResNet-34_finetuned",
}

DISPLAY_LABELS = {
    "vgg11_bn_ft": "VGG-11 BN\n(fine-tuned)",
    "resnet34_ft": "ResNet-34\n(fine-tuned)",
}

SHORT_LABELS = {
    "vgg11_bn_ft": "VGG-11-ft",
    "resnet34_ft": "ResNet-34-ft",
}

OUT_DIR   = ROOT / "results" / "finetuned"
FIG_DIR   = ROOT / "results" / "figures" / "finetuned"
ATK_DIR   = ROOT / "results" / "finetuned" / "attacks"

FIG_DPI = 300


def _rebuild_zip_from_dir(dir_path: Path) -> io.BytesIO:
    prefix = dir_path.name  # PyTorch zip format uses the directory name as archive prefix
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for root, dirs, files in os.walk(str(dir_path)):
            dirs.sort()
            for fname in sorted(files):
                filepath = os.path.join(root, fname)
                rel = os.path.relpath(filepath, str(dir_path)).replace(os.sep, "/")
                zf.write(filepath, f"{prefix}/{rel}")
    buf.seek(0)
    return buf


def load_finetuned_model(
    model_name: str,
    device: torch.device,
) -> nn.Module:
    dir_path = FT_MODEL_DIR[model_name]
    if not dir_path.exists():
        raise FileNotFoundError(
            f"Fine-tuned model directory not found: {dir_path}"
        )

    logger.info("Loading %s from %s …", model_name, dir_path)

    buf = _rebuild_zip_from_dir(dir_path)
    state_dict = torch.load(buf, map_location="cpu", weights_only=False)

    if "vgg11" in model_name:
        model = vgg11_bn(pretrained=False)
    elif "resnet34" in model_name:
        model = resnet34(pretrained=False)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        logger.warning("%s: missing keys in state dict: %s", model_name, missing[:5])
    if unexpected:
        logger.warning("%s: unexpected keys in state dict: %s", model_name, unexpected[:5])

    model.to(device)
    model.eval()
    logger.info("Loaded %s → %s", model_name, device)
    return model


def _make_norm(mean: List[float], std: List[float], device: torch.device):
    m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    s = torch.tensor(std,  device=device).view(1, 3, 1, 1)
    def norm(x: torch.Tensor) -> torch.Tensor:
        return (x.to(device) - m) / s
    return norm


def _make_denorm(mean: List[float], std: List[float]):
    m = torch.tensor(mean).view(1, 3, 1, 1)
    s = torch.tensor(std).view(1, 3, 1, 1)
    def denorm(x: torch.Tensor) -> torch.Tensor:
        return (x * s.to(x.device) + m.to(x.device)).clamp(0.0, 1.0)
    return denorm


def generate_attacks(
    model: nn.Module,
    model_name: str,
    probe_subset: Subset,
    cfg: dict,
    device: torch.device,
) -> None:
    ATK_DIR.mkdir(parents=True, exist_ok=True)
    atk_cfg  = cfg["attacks"]
    data_cfg = cfg["data"]
    batch_sz = data_cfg["eval_batch_size"]
    denorm   = _make_denorm(data_cfg["mean"], data_cfg["std"])

    loader = DataLoader(
        probe_subset, batch_size=batch_sz, shuffle=False, num_workers=0
    )

    attack_specs = {
        "fgsm": torchattacks.FGSM(model, eps=atk_cfg["fgsm"]["eps"]),
        "pgd":  torchattacks.PGD(
            model,
            eps=atk_cfg["pgd"]["eps"],
            alpha=atk_cfg["pgd"]["alpha"],
            steps=atk_cfg["pgd"]["steps"],
        ),
    }

    for atk_name, attack in attack_specs.items():
        out_path = ATK_DIR / f"{model_name}_{atk_name}.pt"
        if out_path.exists():
            logger.info("%s / %s: already exists — skipping.", model_name, atk_name)
            continue

        logger.info("Generating %s for %s …", atk_name.upper(), model_name)
        adv_batches: List[torch.Tensor] = []
        for images, labels in tqdm(loader, desc=f"{model_name}/{atk_name.upper()}", leave=False):
            images = images.to(device)
            labels = labels.to(device)
            adv_norm = attack(images, labels)
            adv_batches.append(denorm(adv_norm).cpu())

        adv_tensor = torch.cat(adv_batches, dim=0)
        torch.save(adv_tensor, out_path)
        logger.info("Saved %s → %s", tuple(adv_tensor.shape), out_path)


@torch.no_grad()
def compute_asr(
    target_model: nn.Module,
    probe_subset: Subset,
    adv_tensor: torch.Tensor,
    cfg: dict,
    device: torch.device,
    batch_size: int = 100,
) -> float:
    target_model.eval()
    data_cfg  = cfg["data"]
    normalize = _make_norm(data_cfg["mean"], data_cfg["std"], device)

    clean_loader = DataLoader(
        probe_subset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    correct_mask      = torch.zeros(len(probe_subset), dtype=torch.bool)
    clean_labels_list: List[torch.Tensor] = []
    offset = 0
    for images, labels in clean_loader:
        images_norm = normalize(images)
        preds = target_model(images_norm).argmax(dim=1).cpu()
        correct_mask[offset: offset + len(labels)] = preds.eq(labels)
        clean_labels_list.append(labels)
        offset += len(labels)

    n_correct = int(correct_mask.sum().item())
    if n_correct == 0:
        logger.warning("Target has 0 correctly classified probe images — ASR=0.0")
        return 0.0

    clean_labels         = torch.cat(clean_labels_list, dim=0)
    adv_correct_subset   = adv_tensor[correct_mask]
    labels_correct       = clean_labels[correct_mask]

    adv_dataset = TensorDataset(adv_correct_subset, labels_correct)
    adv_loader  = DataLoader(adv_dataset, batch_size=batch_size, shuffle=False)

    n_fooled = 0
    for adv_images, labels in adv_loader:
        adv_norm = normalize(adv_images)
        preds = target_model(adv_norm).argmax(dim=1).cpu()
        n_fooled += int(preds.ne(labels).sum().item())

    return n_fooled / n_correct


def compute_similarity(
    models: Dict[str, nn.Module],
    probe_loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, float, float, List[Tuple[int, int]]]:
    """
    Compute CKA matrix, global CKA score, DBS score, and DBS diagonal path
    for the (vgg11_bn_ft, resnet34_ft) pair.

    Returns
    -------
    cka_matrix     : np.ndarray (N_vgg_layers × N_resnet_layers)
    cka_score      : float — mean of cka_matrix
    dbs_score      : float — mean CKA along Bresenham diagonal
    dbs_path       : List of (row, col) diagonal indices
    """
    activations: Dict[str, dict] = {}
    for name, model in models.items():
        extractor = FeatureExtractor(model)
        with extractor:
            activations[name] = extractor.extract(probe_loader, device)
        logger.info("%s: %d Conv2d layers captured.", name, len(activations[name]))

    name_a, name_b = FT_MODEL_NAMES
    acts_a = activations[name_a]
    acts_b = activations[name_b]

    cka_matrix, cka_score = compute_cka_matrix(acts_a, acts_b)
    dbs_path, dbs_score   = compute_dbs(cka_matrix)

    return cka_matrix, cka_score, dbs_score, dbs_path


def save_similarity_csv(cka_score: float, dbs_score: float) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "similarity_scores_finetuned.csv"
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["model_a", "model_b", "cka_score", "dbs_score"])
        writer.writeheader()
        writer.writerow({
            "model_a":   "vgg11_bn_ft",
            "model_b":   "resnet34_ft",
            "cka_score": round(cka_score, 6),
            "dbs_score": round(dbs_score, 6),
        })
    logger.info("Saved similarity → %s", out_path)
    return out_path


def save_asr_csv(asr_results: dict, atk_type: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"asr_matrix_{atk_type}_finetuned.csv"
    fieldnames = ["source_model", "target_model", "asr"]
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for (src, tgt), asr in asr_results.items():
            writer.writerow({"source_model": src, "target_model": tgt, "asr": round(asr, 6)})
    logger.info("Saved ASR (%s) → %s", atk_type.upper(), out_path)
    return out_path


def _savefig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Figure saved → %s", path)


def plot_cka_matrix_with_dbs(
    cka_matrix: np.ndarray,
    dbs_path: List[Tuple[int, int]],
    out_path: Path,
) -> None:
    """
    Figure 1: Layer-level CKA heatmap (VGG-11-ft rows × ResNet-34-ft cols)
    with the Bresenham DBS diagonal path highlighted.
    """
    n_rows, n_cols = cka_matrix.shape
    row_labels = [f"VGG-L{i+1}" for i in range(n_rows)]
    col_labels = [f"Res-L{i+1}" for i in range(n_cols)]

    # Build overlay matrix for DBS path (1 on path, 0 elsewhere)
    dbs_mask = np.zeros_like(cka_matrix, dtype=bool)
    for r, c in dbs_path:
        dbs_mask[r, c] = True

    fig, axes = plt.subplots(1, 2, figsize=(22, max(6, n_rows * 0.45 + 2)),
                             gridspec_kw={"width_ratios": [n_cols, n_cols]})

    ax = axes[0]
    im = ax.imshow(cka_matrix, aspect="auto", cmap="Blues", vmin=0.0, vmax=1.0)
    for r in range(n_rows):
        for c in range(n_cols):
            ax.text(c, r, f"{cka_matrix[r, c]:.2f}",
                    ha="center", va="center", fontsize=6,
                    color="white" if cka_matrix[r, c] > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="CKA Score")
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(col_labels, rotation=90, fontsize=7)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=7)
    ax.set_xlabel("ResNet-34 (fine-tuned) — Layers", fontsize=11)
    ax.set_ylabel("VGG-11 BN (fine-tuned) — Layers", fontsize=11)
    ax.set_title("Layer-Level CKA Similarity Matrix\n(Fine-Tuned VGG-11 vs ResNet-34)",
                 fontsize=12, pad=10)

    ax2 = axes[1]
    cka_display = cka_matrix.copy()
    ax2.imshow(cka_display, aspect="auto", cmap="Blues", vmin=0.0, vmax=1.0, alpha=0.45)
    for r in range(n_rows):
        for c in range(n_cols):
            on_path = dbs_mask[r, c]
            color   = "#D32F2F" if on_path else "black"
            weight  = "bold" if on_path else "normal"
            ax2.text(c, r, f"{cka_matrix[r, c]:.2f}",
                     ha="center", va="center", fontsize=6,
                     color=color, fontweight=weight)
            if on_path:
                rect = mpatches.FancyBboxPatch(
                    (c - 0.47, r - 0.47), 0.94, 0.94,
                    boxstyle="round,pad=0.05",
                    linewidth=1.5, edgecolor="#D32F2F", facecolor="none",
                )
                ax2.add_patch(rect)

    ax2.set_xticks(range(n_cols))
    ax2.set_xticklabels(col_labels, rotation=90, fontsize=7)
    ax2.set_yticks(range(n_rows))
    ax2.set_yticklabels(row_labels, fontsize=7)
    ax2.set_xlabel("ResNet-34 (fine-tuned) — Layers", fontsize=11)
    ax2.set_ylabel("VGG-11 BN (fine-tuned) — Layers", fontsize=11)
    ax2.set_title("DBS Diagonal Path (Bresenham) Overlay\n(highlighted cells = DBS path)",
                 fontsize=12, pad=10)

    # Summary annotations
    dbs_vals = [cka_matrix[r, c] for r, c in dbs_path]
    mean_dbs = float(np.mean(dbs_vals))
    mean_cka = float(cka_matrix.mean())
    fig.text(0.5, -0.01,
             f"Global CKA Score: {mean_cka:.4f}   |   DBS Score: {mean_dbs:.4f}   "
             f"|   DBS path length: {len(dbs_path)} cells / {n_rows*n_cols} total",
             ha="center", fontsize=11, style="italic")

    plt.suptitle("CKA Similarity & DBS Diagonal — Fine-Tuned VGG-11 BN vs ResNet-34",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    _savefig(fig, out_path)


def plot_asr_results(
    asr_fgsm: Dict[Tuple[str, str], float],
    asr_pgd:  Dict[Tuple[str, str], float],
    out_path: Path,
) -> None:
    """
    Figure 2: ASR results for the 2 directed fine-tuned pairs.
    Left: 2×2 heatmap (FGSM). Right: 2×2 heatmap (PGD).
    Bottom: grouped bar chart comparing both attacks and directions.
    """
    fig = plt.figure(figsize=(18, 14))
    gs  = fig.add_gridspec(2, 2, height_ratios=[1.2, 1], hspace=0.45, wspace=0.35)

    models = FT_MODEL_NAMES
    labels = [DISPLAY_LABELS[m] for m in models]

    def _make_asr_matrix(asr_dict):
        mat = pd.DataFrame(np.nan, index=labels, columns=labels)
        for (src, tgt), val in asr_dict.items():
            mat.loc[DISPLAY_LABELS[src], DISPLAY_LABELS[tgt]] = val
        return mat

    mat_fgsm = _make_asr_matrix(asr_fgsm)
    mat_pgd  = _make_asr_matrix(asr_pgd)

    for ax, mat, title in [
        (fig.add_subplot(gs[0, 0]), mat_fgsm, "ASR Heatmap — FGSM"),
        (fig.add_subplot(gs[0, 1]), mat_pgd,  "ASR Heatmap — PGD"),
    ]:
        sns.heatmap(
            mat, annot=True, fmt=".4f", cmap="Reds",
            vmin=0.0, vmax=1.0, linewidths=1.5, linecolor="white",
            mask=mat.isna(), annot_kws={"size": 14, "weight": "bold"},
            ax=ax,
        )
        ax.set_xlabel("Target Model", fontsize=12)
        ax.set_ylabel("Source Model", fontsize=12)
        ax.set_title(title, fontsize=13, pad=10)
        ax.tick_params(axis="x", rotation=0, labelsize=10)
        ax.tick_params(axis="y", rotation=0, labelsize=10)

    ax_bar = fig.add_subplot(gs[1, :])

    pair_labels = []
    fgsm_vals   = []
    pgd_vals    = []
    for src in models:
        for tgt in models:
            if src == tgt:
                continue
            pair_labels.append(f"{SHORT_LABELS[src]}\n→ {SHORT_LABELS[tgt]}")
            fgsm_vals.append(asr_fgsm.get((src, tgt), 0.0))
            pgd_vals.append(asr_pgd.get((src, tgt), 0.0))

    x       = np.arange(len(pair_labels))
    width   = 0.32
    bars_f  = ax_bar.bar(x - width / 2, fgsm_vals, width, label="FGSM",
                          color="#1565C0", alpha=0.85)
    bars_p  = ax_bar.bar(x + width / 2, pgd_vals,  width, label="PGD",
                          color="#B71C1C", alpha=0.85)

    for bar in list(bars_f) + list(bars_p):
        h = bar.get_height()
        ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 0.008,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(pair_labels, fontsize=12)
    ax_bar.set_ylabel("Attack Success Rate (ASR)", fontsize=12)
    ax_bar.set_ylim(0, 1.0)
    ax_bar.set_title("ASR by Transfer Direction and Attack Type — Fine-Tuned Models",
                     fontsize=13)
    ax_bar.legend(fontsize=12)
    ax_bar.grid(axis="y", alpha=0.3)
    ax_bar.axhline(0.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.6,
                   label="50% line")

    plt.suptitle("Attack Success Rate — Fine-Tuned VGG-11 BN and ResNet-34",
                 fontsize=15, y=1.01)
    _savefig(fig, out_path)



def main() -> None:
    cfg    = load_config(ROOT / "configs" / "config.yaml")
    set_global_seeds(cfg["seed"])
    device = get_device()

    logger.info("=" * 60)
    logger.info("STAGE 1: Loading fine-tuned models")
    logger.info("=" * 60)

    models: Dict[str, nn.Module] = {}
    for name in FT_MODEL_NAMES:
        models[name] = load_finetuned_model(name, device)

    probe_subset, _, probe_loader = build_probe_set(cfg)

    logger.info("=" * 60)
    logger.info("STAGE 2: Generating adversarial examples")
    logger.info("=" * 60)

    for name, model in models.items():
        generate_attacks(model, name, probe_subset, cfg, device)

    logger.info("=" * 60)
    logger.info("STAGE 3: Computing ASR")
    logger.info("=" * 60)

    asr_results: Dict[str, Dict[Tuple[str, str], float]] = {"fgsm": {}, "pgd": {}}

    for atk_type in ["fgsm", "pgd"]:
        adv_tensors: Dict[str, torch.Tensor] = {}
        for src in FT_MODEL_NAMES:
            pt_file = ATK_DIR / f"{src}_{atk_type}.pt"
            if not pt_file.exists():
                raise FileNotFoundError(
                    f"Attack tensor not found: {pt_file}. "
                    "Run attack generation first."
                )
            adv_tensors[src] = torch.load(pt_file, map_location="cpu", weights_only=False)

        for src in FT_MODEL_NAMES:
            for tgt in FT_MODEL_NAMES:
                if src == tgt:
                    continue
                logger.info("  ASR [%s]: %s → %s", atk_type.upper(), src, tgt)
                asr = compute_asr(
                    target_model=models[tgt],
                    probe_subset=probe_subset,
                    adv_tensor=adv_tensors[src],
                    cfg=cfg,
                    device=device,
                )
                asr_results[atk_type][(src, tgt)] = asr
                logger.info("    ASR = %.4f", asr)

        save_asr_csv(asr_results[atk_type], atk_type)

    logger.info("=" * 60)
    logger.info("STAGE 4: Computing CKA and DBS")
    logger.info("=" * 60)

    cka_matrix, cka_score, dbs_score, dbs_path = compute_similarity(
        models, probe_loader, device
    )
    logger.info("CKA Score: %.4f", cka_score)
    logger.info("DBS Score: %.4f", dbs_score)
    save_similarity_csv(cka_score, dbs_score)

    logger.info("=" * 60)
    logger.info("STAGE 5: Generating figures")
    logger.info("=" * 60)

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Figure 1: CKA matrix with DBS path …")
    plot_cka_matrix_with_dbs(
        cka_matrix, dbs_path,
        FIG_DIR / "fig1_cka_matrix_with_dbs.png",
    )

    logger.info("Figure 2: ASR results …")
    plot_asr_results(
        asr_results["fgsm"], asr_results["pgd"],
        FIG_DIR / "fig2_asr_results.png",
    )


    logger.info("=" * 60)
    logger.info("SUMMARY — Fine-Tuned VGG-11 BN ↔ ResNet-34")
    logger.info("=" * 60)
    logger.info("  CKA Score : %.4f", cka_score)
    logger.info("  DBS Score : %.4f", dbs_score)
    for atk in ["fgsm", "pgd"]:
        for (src, tgt), val in sorted(asr_results[atk].items()):
            logger.info("  ASR [%-4s] %s → %s : %.4f", atk.upper(), src, tgt, val)
    logger.info("")
    logger.info("CSVs  → %s", OUT_DIR)
    logger.info("Figs  → %s", FIG_DIR)
    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
