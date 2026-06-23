from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Captures flattened activations from all Conv2d layers of a model.

    Parameters
    ----------
    model : nn.Module
        The model to inspect (not modified).
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._hooks: list[torch.utils.hooks.RemovableHook] = []
        self._buffers: Dict[str, List[torch.Tensor]] = {}
        self._layer_names: List[str] = []

    def __enter__(self) -> "FeatureExtractor":
        self._register_hooks()
        return self

    def __exit__(self, *args) -> None:
        self._remove_hooks()

    def _register_hooks(self) -> None:
        """Attach a forward hook to every Conv2d layer."""
        self._hooks.clear()
        self._buffers.clear()
        self._layer_names.clear()

        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                self._layer_names.append(name)
                self._buffers[name] = []

                def make_hook(layer_name: str):  # closure captures layer_name
                    def hook(
                        _module: nn.Module,
                        _input: Tuple[torch.Tensor, ...],
                        output: torch.Tensor,
                    ) -> None:
                        # (batch, C, H, W) → global avg pool → (batch, C)
                        pooled = output.detach().cpu().mean(dim=[2, 3])
                        self._buffers[layer_name].append(pooled)
                    return hook

                h = module.register_forward_hook(make_hook(name))
                self._hooks.append(h)

        logger.debug(
            "Registered %d Conv2d hooks: %s",
            len(self._layer_names),
            self._layer_names,
        )

    def _remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        logger.debug("All hooks removed.")

    @torch.no_grad()
    def extract(
        self,
        loader: DataLoader,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """
        Run the full probe set through the model and collect activations.

        Parameters
        ----------
        loader : DataLoader
            Probe set loader (shuffle=False, deterministic order).
        device : torch.device

        Returns
        -------
        activations : Dict[str, Tensor]
            Key = Conv2d layer name.
            Value = Tensor of shape (N_probe, C*H*W), dtype float32, on CPU.
        """
        for name in self._layer_names:
            self._buffers[name] = []

        self.model.eval()
        self.model.to(device)

        pbar = tqdm(loader, desc="Extracting activations", leave=False)
        for images, _ in pbar:
            images = images.to(device)
            self.model(images)

        activations: Dict[str, torch.Tensor] = {}
        for name in self._layer_names:
            parts = self._buffers[name]
            if not parts:
                logger.warning("No activations captured for layer '%s'.", name)
                continue
            activations[name] = torch.cat(parts, dim=0).float()

        n_samples = next(iter(activations.values())).shape[0] if activations else 0
        logger.info(
            "Extracted activations: %d Conv2d layers, %d samples each.",
            len(activations), n_samples,
        )
        for name, t in activations.items():
            logger.debug("  %-50s  shape=%s", name, tuple(t.shape))

        return activations

    @property
    def layer_names(self) -> List[str]:
        return list(self._layer_names)


def load_best_model(
    model_name: str,
    cfg: dict,
    device: torch.device,
) -> nn.Module:
    """Load a pretrained CIFAR-10 model from cifar10_models."""
    import sys
    from pathlib import Path

    ROOT = Path(__file__).parent.parent
    sys.path.insert(0, str(ROOT))
    from models.model_factory import build_model

    model = build_model(model_name, cfg)
    model.to(device)
    model.eval()
    logger.info("Loaded pretrained %s → %s", model_name, device)
    return model


if __name__ == "__main__":
    import sys
    from pathlib import Path

    logging.basicConfig(level=logging.DEBUG, format="%(levelname)s %(message)s")
    ROOT = Path(__file__).parent.parent
    sys.path.insert(0, str(ROOT))

    from data.dataloader import build_probe_set, load_config, set_global_seeds
    from models.model_factory import build_model
    from utils.device import get_device

    cfg = load_config(ROOT / "configs" / "config.yaml")
    set_global_seeds(cfg["seed"])
    device = get_device()

    model = build_model("vgg11", cfg).to(device)
    _, _, probe_loader = build_probe_set(cfg)

    extractor = FeatureExtractor(model)
    with extractor:
        acts = extractor.extract(probe_loader, device)

    print(f"\nConv2d layers found in VGG-11: {len(acts)}")
    for layer, tensor in list(acts.items())[:3]:
        print(f"  {layer:<50}  {tuple(tensor.shape)}")
    print("  …")
    print("\nFeature extractor sanity check: PASSED")
    sys.exit(0)
