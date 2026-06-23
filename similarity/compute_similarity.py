from __future__ import annotations

import csv
import itertools
import logging
import sys
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from data.dataloader import build_probe_set, load_config, set_global_seeds
from similarity.cka import compute_cka_matrix
from similarity.dbs import compute_dbs
from similarity.feature_extractor import FeatureExtractor, load_best_model
from utils.device import get_device

logger = logging.getLogger(__name__)

FIELDNAMES = [
    "model_a", "model_b", "pair_type",
    "n_layers_a", "n_layers_b",
    "cka_score", "dbs_score",
]


def _pair_type(cfg: dict, name_a: str, name_b: str) -> str:
    fam_a = cfg["models"][name_a]["family"]
    fam_b = cfg["models"][name_b]["family"]
    return "intrafamily" if fam_a == fam_b else "interfamily"


def run(cfg: dict) -> None:
    device = get_device()
    set_global_seeds(cfg["seed"])

    _, _, probe_loader = build_probe_set(cfg)
    model_names = list(cfg["models"].keys())
    pairs = list(itertools.combinations(model_names, 2))

    out_path = Path(cfg["paths"]["similarity_csv"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    activations_cache: dict[str, dict] = {}  # each model forward-passed only once

    logger.info("Extracting activations for all 6 models …")
    for name in tqdm(model_names, desc="Models"):
        model = load_best_model(name, cfg, device)
        extractor = FeatureExtractor(model)
        with extractor:
            activations_cache[name] = extractor.extract(probe_loader, device)

    logger.info("Computing CKA + DBS for %d pairs …", len(pairs))
    rows = []
    for name_a, name_b in tqdm(pairs, desc="Pairs"):
        acts_a = activations_cache[name_a]
        acts_b = activations_cache[name_b]

        cka_matrix, cka_score = compute_cka_matrix(acts_a, acts_b)
        _, dbs_score = compute_dbs(cka_matrix)

        rows.append({
            "model_a":    name_a,
            "model_b":    name_b,
            "pair_type":  _pair_type(cfg, name_a, name_b),
            "n_layers_a": len(acts_a),
            "n_layers_b": len(acts_b),
            "cka_score":  round(cka_score, 6),
            "dbs_score":  round(dbs_score, 6),
        })
        logger.info(
            "  %-10s ↔ %-10s  CKA=%.4f  DBS=%.4f",
            name_a, name_b, cka_score, dbs_score,
        )

    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Saved %d rows → %s", len(rows), out_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    cfg = load_config(ROOT / "configs" / "config.yaml")
    run(cfg)
