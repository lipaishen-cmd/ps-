"""Shared RNG seeding, capture, and restore utilities."""

from __future__ import annotations

import random
from typing import Any, Dict, Optional

import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy (if installed), PyTorch CPU, and CUDA RNGs."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> Dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and CUDA RNG states."""
    numpy_rng = None
    try:
        import numpy as np

        numpy_rng = np.random.get_state()
    except ImportError:
        pass
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return {
        "python_rng": random.getstate(),
        "numpy_rng": numpy_rng,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": cuda_rng,
    }


def restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    """Restore Python, NumPy, PyTorch CPU, and CUDA RNG states from a snapshot."""
    if not state:
        return
    if state.get("python_rng") is not None:
        random.setstate(state["python_rng"])
    if state.get("numpy_rng") is not None:
        try:
            import numpy as np

            np.random.set_state(state["numpy_rng"])
        except ImportError:
            pass
    torch_rng = state.get("torch_rng")
    if torch_rng is not None:
        if isinstance(torch_rng, torch.Tensor):
            torch_rng = torch_rng.detach().cpu().to(dtype=torch.uint8)
        torch.set_rng_state(torch_rng)
    cuda_rng = state.get("cuda_rng")
    if cuda_rng is not None and torch.cuda.is_available():
        normalized = [
            s.detach().cpu().to(dtype=torch.uint8) if isinstance(s, torch.Tensor) else s
            for s in cuda_rng
        ]
        torch.cuda.set_rng_state_all(normalized)
