from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from data.dataloader import load_config

logger = logging.getLogger(__name__)

MODEL_ORDER = ["vgg11_bn", "vgg16_bn", "vgg19_bn", "resnet18", "resnet34", "resnet50"]
MODEL_LABELS = {
    "vgg11_bn":  "VGG-11 BN",
    "vgg16_bn":  "VGG-16 BN",
    "vgg19_bn":  "VGG-19 BN",
    "resnet18":  "ResNet-18",
    "resnet34":  "ResNet-34",
    "resnet50":  "ResNet-50",
}
FIG_DPI = 300


def _savefig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved → %s", path)


def _build_sym_matrix(df: pd.DataFrame, value_col: str, models: list[str]) -> pd.DataFrame:
    mat = pd.DataFrame(np.eye(len(models)), index=models, columns=models)
    for _, row in df.iterrows():
        a, b, v = row["model_a"], row["model_b"], row[value_col]
        mat.loc[a, b] = v
        mat.loc[b, a] = v
    return mat.loc[models, models]


def _draw_similarity_heatmap(sim_df: pd.DataFrame, value_col: str, title: str, ax: plt.Axes) -> None:
    mat = _build_sym_matrix(sim_df, value_col, MODEL_ORDER)
    labels = [MODEL_LABELS[m] for m in MODEL_ORDER]
    mat.index = labels
    mat.columns = labels
    sns.heatmap(
        mat, annot=True, fmt=".3f", cmap="Blues",
        vmin=0.0, vmax=1.0, linewidths=0.5, linecolor="white", ax=ax,
        annot_kws={"size": 10},
    )
    ax.axhline(3, color="black", linewidth=2)
    ax.axvline(3, color="black", linewidth=2)
    ax.set_title(title, fontsize=13, pad=12)
    ax.tick_params(axis="x", rotation=45, labelsize=9)
    ax.tick_params(axis="y", rotation=0, labelsize=9)


def _draw_asr_heatmap(asr_df: pd.DataFrame, attack_type: str, ax: plt.Axes) -> None:
    labels = [MODEL_LABELS[m] for m in MODEL_ORDER]
    mat = pd.DataFrame(np.nan, index=labels, columns=labels)
    for _, row in asr_df.iterrows():
        src_lbl = MODEL_LABELS.get(row["source_model"], row["source_model"])
        tgt_lbl = MODEL_LABELS.get(row["target_model"], row["target_model"])
        mat.loc[src_lbl, tgt_lbl] = row["asr"]
    sns.heatmap(
        mat, annot=True, fmt=".3f", cmap="Reds",
        vmin=0.0, vmax=1.0, linewidths=0.5, linecolor="white",
        ax=ax, mask=mat.isna(), annot_kws={"size": 10},
    )
    ax.axhline(3, color="black", linewidth=2)
    ax.axvline(3, color="black", linewidth=2)
    ax.set_xlabel("Target Model", fontsize=11)
    ax.set_ylabel("Source Model", fontsize=11)
    ax.set_title(f"ASR Heatmap — {attack_type.upper()}", fontsize=13, pad=12)
    ax.tick_params(axis="x", rotation=45, labelsize=9)
    ax.tick_params(axis="y", rotation=0, labelsize=9)


def _draw_correlation_bar(corr_df: pd.DataFrame, ax: plt.Axes) -> None:
    subgroups = corr_df["subgroup"].unique().tolist()
    bar_width = 0.2
    x = np.arange(len(subgroups))
    offsets    = {"fgsm_cka": -1.5, "fgsm_dbs": -0.5, "pgd_cka": 0.5, "pgd_dbs": 1.5}
    colors     = {"fgsm_cka": "#1565C0", "fgsm_dbs": "#42A5F5",
                  "pgd_cka":  "#B71C1C", "pgd_dbs":  "#EF9A9A"}
    labels_map = {"fgsm_cka": "CKA / FGSM", "fgsm_dbs": "DBS / FGSM",
                  "pgd_cka":  "CKA / PGD",  "pgd_dbs":  "DBS / PGD"}

    for atk in ["fgsm", "pgd"]:
        sub_atk = corr_df[corr_df["attack_type"] == atk].set_index("subgroup")
        for metric in ["cka", "dbs"]:
            key = f"{atk}_{metric}"
            vals = []
            for sg in subgroups:
                if sg in sub_atk.index:
                    v = sub_atk.loc[sg, f"r_{metric}"]
                    vals.append(float(v) if v != "nan" else 0.0)
                else:
                    vals.append(0.0)
            ax.bar(x + offsets[key] * bar_width, vals,
                   width=bar_width, color=colors[key],
                   label=labels_map[key], alpha=0.85)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(subgroups, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Pearson r", fontsize=12)
    ax.set_title("Pearson r: CKA vs DBS Correlation with ASR by Subgroup", fontsize=13)
    ax.legend(fontsize=10, loc="lower right")
    ax.set_ylim(-1.0, 1.0)
    ax.grid(axis="y", alpha=0.3)


def plot_combined_similarity(sim_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    _draw_similarity_heatmap(sim_df, "cka_score", "CKA Similarity Matrix", axes[0])
    _draw_similarity_heatmap(sim_df, "dbs_score", "DBS Similarity Matrix", axes[1])
    plt.suptitle("Representational Similarity Between Models", fontsize=15, y=1.02)
    plt.tight_layout()
    _savefig(fig, out_path)


def plot_combined_asr(fgsm_df: pd.DataFrame, pgd_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    _draw_asr_heatmap(fgsm_df, "fgsm", axes[0])
    _draw_asr_heatmap(pgd_df,  "pgd",  axes[1])
    plt.suptitle("Attack Success Rate — Adversarial Transferability", fontsize=15, y=1.02)
    plt.tight_layout()
    _savefig(fig, out_path)


def plot_correlation_bar(corr_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    _draw_correlation_bar(corr_df, ax)
    plt.tight_layout()
    _savefig(fig, out_path)


def run(cfg: dict) -> None:
    fig_dir = Path(cfg["paths"]["figures_dir"])
    res_dir = Path(cfg["paths"]["results_dir"])

    sim_df  = pd.read_csv(cfg["paths"]["similarity_csv"])
    corr_df = pd.read_csv(cfg["paths"]["correlation_csv"])
    fgsm_df = pd.read_csv(res_dir / "asr_matrix_fgsm.csv")
    pgd_df  = pd.read_csv(res_dir / "asr_matrix_pgd.csv")

    plot_combined_similarity(sim_df, fig_dir / "combined_similarity.png")
    plot_combined_asr(fgsm_df, pgd_df, fig_dir / "combined_asr.png")
    plot_correlation_bar(corr_df, fig_dir / "correlation_bar.png")

    logger.info("All 3 figures generated in %s", fig_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(ROOT / "configs" / "config.yaml")
    run(cfg)
