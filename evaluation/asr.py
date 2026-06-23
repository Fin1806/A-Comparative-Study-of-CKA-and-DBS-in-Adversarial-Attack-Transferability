from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from data.dataloader import build_probe_set, load_config, set_global_seeds
from similarity.feature_extractor import load_best_model
from utils.device import get_device

logger = logging.getLogger(__name__)

FIELDNAMES = [
    "source_model", "target_model", "pair_type",
    "source_family", "target_family",
    "source_scale", "target_scale",
    "asr",
]


def _make_norm(mean: list[float], std: list[float], device: torch.device):
    """Return a normalisation tensor pair (mean, std) on `device`."""
    m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    s = torch.tensor(std,  device=device).view(1, 3, 1, 1)
    def norm(x: torch.Tensor) -> torch.Tensor:
        return (x.to(device) - m) / s
    return norm


@torch.no_grad()
def compute_asr(
    target_model: nn.Module,
    clean_subset,
    adv_tensor: torch.Tensor,
    cfg: dict,
    device: torch.device,
    batch_size: int = 100,
) -> float:
    """
    Compute ASR for one (source, target, attack_type) triple.

    Parameters
    ----------
    target_model  : already loaded and eval() model on `device`
    clean_subset  : the probe Subset (same 1000 images, unnormalised raw)
    adv_tensor    : (1000, 3, 32, 32) float32 tensor in [0, 1]
    cfg           : master config dict
    device        : torch.device

    Returns
    -------
    asr : float in [0, 1]
    """
    target_model.eval()
    data_cfg = cfg["data"]
    normalize = _make_norm(data_cfg["mean"], data_cfg["std"], device)

    clean_loader = DataLoader(
        clean_subset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    correct_mask = torch.zeros(len(clean_subset), dtype=torch.bool)
    clean_labels_list = []
    offset = 0
    for images, labels in clean_loader:
        images_norm = normalize(images)
        preds = target_model(images_norm).argmax(dim=1).cpu()
        correct_mask[offset: offset + len(labels)] = preds.eq(labels)
        clean_labels_list.append(labels)
        offset += len(labels)

    n_correct = correct_mask.sum().item()
    if n_correct == 0:
        logger.warning("Target model has 0 correctly classified probe images — ASR undefined (0.0).")
        return 0.0

    clean_labels = torch.cat(clean_labels_list, dim=0)
    adv_correct_subset = adv_tensor[correct_mask]
    labels_correct = clean_labels[correct_mask]

    adv_dataset = TensorDataset(adv_correct_subset, labels_correct)
    adv_loader  = DataLoader(adv_dataset, batch_size=batch_size, shuffle=False)

    n_fooled = 0
    for adv_images, labels in adv_loader:
        adv_norm = normalize(adv_images)
        preds = target_model(adv_norm).argmax(dim=1).cpu()
        n_fooled += preds.ne(labels).sum().item()

    asr = n_fooled / n_correct
    return asr


def run(cfg: dict) -> None:
    device = get_device()
    set_global_seeds(cfg["seed"])

    probe_subset, _, _ = build_probe_set(cfg)
    model_names = list(cfg["models"].keys())
    atk_dir  = Path(cfg["paths"]["attacks_dir"])
    out_dir  = Path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    for atk_type in ["fgsm", "pgd"]:
        out_path = out_dir / f"asr_matrix_{atk_type}.csv"
        rows: list[dict] = []

        logger.info("Evaluating ASR for %s …", atk_type.upper())

        adv_tensors: dict[str, torch.Tensor] = {}
        for src in model_names:
            pt_file = atk_dir / f"{src}_{atk_type}.pt"
            if not pt_file.exists():
                raise FileNotFoundError(
                    f"Missing adversarial tensor: {pt_file}. "
                    "Run attacks/generate_attacks.py first."
                )
            adv_tensors[src] = torch.load(pt_file, map_location="cpu")

        target_models: dict[str, nn.Module] = {}
        for name in tqdm(model_names, desc="Loading target models"):
            target_models[name] = load_best_model(name, cfg, device)

        pair_bar = tqdm(
            [(s, t) for s in model_names for t in model_names if s != t],
            desc=f"ASR ({atk_type.upper()})",
        )
        for src, tgt in pair_bar:
            src_cfg = cfg["models"][src]
            tgt_cfg = cfg["models"][tgt]
            pair_type = (
                "intrafamily" if src_cfg["family"] == tgt_cfg["family"]
                else "interfamily"
            )

            asr = compute_asr(
                target_model=target_models[tgt],
                clean_subset=probe_subset,
                adv_tensor=adv_tensors[src],
                cfg=cfg,
                device=device,
            )

            rows.append({
                "source_model":  src,
                "target_model":  tgt,
                "pair_type":     pair_type,
                "source_family": src_cfg["family"],
                "target_family": tgt_cfg["family"],
                "source_scale":  src_cfg["scale"],
                "target_scale":  tgt_cfg["scale"],
                "asr":           round(asr, 6),
            })
            pair_bar.set_postfix(src=src, tgt=tgt, asr=f"{asr:.3f}")
            logger.info(
                "  %s → %s [%s]  ASR=%.4f",
                src, tgt, pair_type, asr,
            )

        with open(out_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Saved %d rows → %s", len(rows), out_path)

    import pandas as pd
    df = pd.read_csv(out_dir / "asr_matrix_fgsm.csv")
    logger.info("Intrafamily FGSM ASR:\n%s", df[df["pair_type"] == "intrafamily"][["source_model","target_model","asr"]].to_string())


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    cfg = load_config(ROOT / "configs" / "config.yaml")
    run(cfg)
