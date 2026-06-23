from __future__ import annotations

import logging
from typing import Dict

import torch
import torch.nn as nn
from cifar10_models.vgg import vgg11_bn, vgg16_bn, vgg19_bn
from cifar10_models.resnet import resnet18, resnet34, resnet50

logger = logging.getLogger(__name__)

_ARCH_REGISTRY: dict[str, callable] = {
    "vgg11_bn":  vgg11_bn,
    "vgg16_bn":  vgg16_bn,
    "vgg19_bn":  vgg19_bn,
    "resnet18":  resnet18,
    "resnet34":  resnet34,
    "resnet50":  resnet50,
}


def build_model(model_name: str, cfg: dict) -> nn.Module:
    model_cfg = cfg["models"][model_name]
    arch: str = model_cfg["arch"]

    if arch not in _ARCH_REGISTRY:
        raise ValueError(
            f"Unknown arch '{arch}'. Supported: {list(_ARCH_REGISTRY)}"
        )

    model: nn.Module = _ARCH_REGISTRY[arch](pretrained=True)
    model.eval()

    logger.info(
        "Loaded pretrained %s (family=%s, scale=%s).",
        model_name, model_cfg["family"], model_cfg["scale"],
    )
    return model


def build_all_models(cfg: dict) -> Dict[str, nn.Module]:
    return {name: build_model(name, cfg) for name in cfg["models"]}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from data.dataloader import load_config

    cfg = load_config(Path(__file__).parent.parent / "configs" / "config.yaml")
    models = build_all_models(cfg)

    print(f"\n{'Model':<12} {'Params':>12}  {'Output'}")
    print("-" * 40)
    dummy = torch.randn(2, 3, 32, 32)
    for name, m in models.items():
        m.eval()
        with torch.no_grad():
            out = m(dummy)
        assert out.shape == (2, 10), (
            f"{name}: expected output shape (2,10), got {out.shape}"
        )
        params = count_parameters(m)
        print(f"{name:<12} {params:>12,}  {tuple(out.shape)}")

    print("\nAll models output 10 classes — PASSED")
    sys.exit(0)
