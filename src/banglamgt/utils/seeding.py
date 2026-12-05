"""Global seeding. All project randomness goes through here."""

from __future__ import annotations

import os
import random

import numpy as np

DEFAULT_SEED = 20260707


def set_seed(seed: int = DEFAULT_SEED) -> np.random.Generator:
    """Seed python, numpy (legacy + new API), torch if present. Returns a Generator
    for code that should use per-call rng rather than global state (e.g. attacks)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return np.random.default_rng(seed)
