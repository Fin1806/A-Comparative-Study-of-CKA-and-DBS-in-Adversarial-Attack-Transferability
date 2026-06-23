from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from data.dataloader import load_config, set_global_seeds

STAGES = ["similarity", "attacks", "asr", "correlation", "plots"]


def setup_logging(cfg: dict, log_file: Path) -> None:
    log_cfg = cfg["logging"]
    fmt  = log_cfg["format"]
    dfmt = log_cfg["datefmt"]
    lvl  = getattr(logging, log_cfg["level"], logging.INFO)

    log_file.parent.mkdir(parents=True, exist_ok=True)
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, mode="a", encoding="utf-8"),
    ]
    logging.basicConfig(level=lvl, format=fmt, datefmt=dfmt, handlers=handlers)


def stage_similarity(cfg: dict) -> None:
    from similarity.compute_similarity import run
    run(cfg)


def stage_attacks(cfg: dict) -> None:
    from attacks.generate_attacks import run
    run(cfg)


def stage_asr(cfg: dict) -> None:
    from evaluation.asr import run
    run(cfg)


def stage_correlation(cfg: dict) -> None:
    from evaluation.correlation import run
    run(cfg)


def stage_plots(cfg: dict) -> None:
    from visualization.plots import run
    run(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CKA/DBS adversarial transferability pipeline",
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "config.yaml"),
        help="Path to config.yaml (default: configs/config.yaml)",
    )
    parser.add_argument(
        "--skip", nargs="+", choices=STAGES, default=[],
        metavar="STAGE",
        help="Stages to skip.",
    )
    parser.add_argument(
        "--only", nargs="+", choices=STAGES, default=None,
        metavar="STAGE",
        help="Run ONLY these stages (overrides --skip).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seeds(cfg["seed"])

    log_file = Path(cfg["paths"]["results_dir"]) / "experiment.log"
    setup_logging(cfg, log_file)
    logger = logging.getLogger("main")

    if args.only:
        active_stages = [s for s in STAGES if s in args.only]
    else:
        active_stages = [s for s in STAGES if s not in args.skip]

    logger.info("Pipeline stages to run: %s", active_stages)

    stage_fns = {
        "similarity":  lambda: stage_similarity(cfg),
        "attacks":     lambda: stage_attacks(cfg),
        "asr":         lambda: stage_asr(cfg),
        "correlation": lambda: stage_correlation(cfg),
        "plots":       lambda: stage_plots(cfg),
    }

    for stage_name in active_stages:
        logger.info("=" * 60)
        logger.info("STAGE: %s", stage_name.upper())
        logger.info("=" * 60)
        try:
            stage_fns[stage_name]()
        except Exception:
            logger.exception("Stage '%s' failed — stopping pipeline.", stage_name)
            sys.exit(1)

    logger.info("=" * 60)
    logger.info("Pipeline complete.")
    logger.info("Results in: %s", cfg["paths"]["results_dir"])
    logger.info("Log file  : %s", log_file)


if __name__ == "__main__":
    main()
