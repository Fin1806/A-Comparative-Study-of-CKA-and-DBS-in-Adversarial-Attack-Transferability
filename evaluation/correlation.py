from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from data.dataloader import load_config

logger = logging.getLogger(__name__)

FIELDNAMES = [
    "subgroup", "attack_type", "n_pairs",
    "r_cka", "p_cka",
    "r_dbs", "p_dbs",
    "winner",
]


def _filter_df(df: pd.DataFrame, filter_dict: dict[str, Any]) -> pd.DataFrame:
    """Apply all key=value constraints from filter_dict to df."""
    mask = pd.Series([True] * len(df), index=df.index)
    for col, val in filter_dict.items():
        if col in df.columns:
            mask &= df[col] == val
    return df[mask]


def _pearson_safe(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return (r, p); returns (nan, nan) if fewer than 3 points."""
    if len(x) < 3:
        logger.warning("Only %d data points — Pearson r not meaningful.", len(x))
        return float("nan"), float("nan")
    r, p = pearsonr(x, y)
    return float(r), float(p)


def _build_joined(
    sim_df: pd.DataFrame,
    asr_df: pd.DataFrame,
) -> pd.DataFrame:
    sim_lookup: dict[frozenset, pd.Series] = {
        frozenset([row["model_a"], row["model_b"]]): row
        for _, row in sim_df.iterrows()
    }

    records = []
    for _, asr_row in asr_df.iterrows():
        src = asr_row["source_model"]
        tgt = asr_row["target_model"]
        key = frozenset([src, tgt])

        if key not in sim_lookup:
            logger.warning("No similarity entry for pair (%s, %s) — skipping.", src, tgt)
            continue

        sim_row = sim_lookup[key]

        records.append({
            "source_model":  src,
            "target_model":  tgt,
            "pair_type":     asr_row["pair_type"],
            "source_family": asr_row["source_family"],
            "target_family": asr_row["target_family"],
            "source_scale":  asr_row["source_scale"],
            "target_scale":  asr_row["target_scale"],
            "asr":           float(asr_row["asr"]),
            "cka_score":     float(sim_row["cka_score"]),
            "dbs_score":     float(sim_row["dbs_score"]),
        })

    return pd.DataFrame(records)


def run(cfg: dict) -> None:
    results_dir = Path(cfg["paths"]["results_dir"])
    sim_path  = Path(cfg["paths"]["similarity_csv"])
    out_path  = Path(cfg["paths"]["correlation_csv"])

    sim_df = pd.read_csv(sim_path)
    logger.info("Loaded similarity scores: %d pairs", len(sim_df))

    rows: list[dict] = []

    for atk_type in ["fgsm", "pgd"]:
        asr_path = results_dir / f"asr_matrix_{atk_type}.csv"
        asr_df   = pd.read_csv(asr_path)
        logger.info("Loaded ASR (%s): %d directed pairs", atk_type.upper(), len(asr_df))

        joined = _build_joined(sim_df, asr_df)
        logger.info("Joined dataset: %d rows", len(joined))

        subgroup_cfgs = cfg["correlation"]["subgroups"]

        for sg_cfg in subgroup_cfgs:
            sg_name = sg_cfg["name"]
            filt    = sg_cfg.get("filter", {})

            sub = _filter_df(joined, filt)

            # Special handling for VGG↔ResNet (interfamily only between the two families)
            if sg_name == "VGG_vs_ResNet":
                sub = joined[joined["pair_type"] == "interfamily"]

            if len(sub) == 0:
                logger.warning("Subgroup '%s' is empty — skipping.", sg_name)
                continue

            cka_vals = sub["cka_score"].values
            dbs_vals = sub["dbs_score"].values
            asr_vals = sub["asr"].values

            r_cka, p_cka = _pearson_safe(cka_vals, asr_vals)
            r_dbs, p_dbs = _pearson_safe(dbs_vals, asr_vals)

            if np.isnan(r_cka) or np.isnan(r_dbs):
                winner = "N/A"
            else:
                winner = "CKA" if abs(r_cka) > abs(r_dbs) else "DBS"

            row = {
                "subgroup":    sg_name,
                "attack_type": atk_type,
                "n_pairs":     len(sub),
                "r_cka":       round(r_cka, 6) if not np.isnan(r_cka) else "nan",
                "p_cka":       round(p_cka, 6) if not np.isnan(p_cka) else "nan",
                "r_dbs":       round(r_dbs, 6) if not np.isnan(r_dbs) else "nan",
                "p_dbs":       round(p_dbs, 6) if not np.isnan(p_dbs) else "nan",
                "winner":      winner,
            }
            rows.append(row)

            logger.info(
                "%-25s [%s]  n=%2d  r_CKA=%+.4f (p=%.4f)  r_DBS=%+.4f (p=%.4f)  → %s",
                sg_name, atk_type.upper(), len(sub),
                r_cka if not np.isnan(r_cka) else 0,
                p_cka if not np.isnan(p_cka) else 1,
                r_dbs if not np.isnan(r_dbs) else 0,
                p_dbs if not np.isnan(p_dbs) else 1,
                winner,
            )

    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Saved %d correlation rows → %s", len(rows), out_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    cfg = load_config(ROOT / "configs" / "config.yaml")
    run(cfg)
