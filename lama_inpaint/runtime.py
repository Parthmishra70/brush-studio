"""TorchScript LaMA execution, independent of detection and GUI frameworks."""

import numpy as np
import torch

from .model_store import ModelError, ensure_model, verify_stream
from .processing import InpaintProcessor


def _jit_load(stream, map_location):
    """torch.jit.load, also on builds that keep it only in _serialization."""
    loader = getattr(torch.jit, "load", None)
    if loader is None:
        from torch.jit._serialization import load as loader
    return loader(stream, map_location=map_location)


def _best_device():
    """Return the fastest available device: MPS > CUDA > CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class LamaInpaint(InpaintProcessor):
    """Load verified LaMA on the best available device (MPS > CUDA > CPU)."""

    def __init__(self, device="auto", *, cache_dir=None, download=True):
        """Verify the pinned artifact and load an evaluation-only model."""
        if device == "auto":
            device = _best_device()
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda", "mps"}:
            raise ValueError(f"Unsupported device: {device}")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for LaMA but PyTorch cannot use it")
        if self.device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available on this system")
        path = ensure_model(cache_dir, download=download)
        try:
            with path.open("rb") as stream:
                verify_stream(stream)
                self.model = (
                    _jit_load(stream, "cpu").eval().to(self.device)
                )
        except (OSError, RuntimeError) as exc:
            raise ModelError(
                f"Could not load verified LaMA weights on {self.device}: {exc}"
            ) from exc
        super().__init__(self._predict)

    @torch.inference_mode()
    def _predict(self, image, mask):
        """Run normalized NCHW tensors and validate finite RGB output before quantization."""
        rgb = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32) / 255.0
        selected = np.ascontiguousarray(mask[None] > 0, dtype=np.int64)
        result = self.model(
            torch.from_numpy(rgb)[None].to(self.device),
            torch.from_numpy(selected)[None].to(self.device),
        )
        if result.shape != (1, 3, *mask.shape) or not torch.isfinite(result).all():
            raise RuntimeError("LaMA returned invalid dimensions or non-finite pixels")
        rgb = result[0].permute(1, 2, 0).cpu().numpy()
        return np.clip(rgb * 255, 0, 255).astype(np.uint8)
