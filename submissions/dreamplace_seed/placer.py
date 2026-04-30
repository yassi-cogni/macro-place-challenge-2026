"""
DREAMPlace-style seed — standalone submission.

Wraps macro_place.dreamplace_seed.DreamPlaceSeed in the submission contract
so the placer can be benchmarked via:

    uv run evaluate submissions/dreamplace_seed/placer.py
    uv run evaluate submissions/dreamplace_seed/placer.py --all

This version is intended as a *seed* for evolutionary search (mononoke_v5,
shinka_v4). The score it achieves standalone is the lower bound that
evolution starts from.
"""

import torch

from macro_place.benchmark import Benchmark
from macro_place.dreamplace_seed import DreamPlaceSeed, DreamPlaceConfig


class DreamPlaceSeedPlacer:
    """Submission entry point. Contract: place(benchmark) -> Tensor[N, 2]."""

    def __init__(self, time_budget_s: float = 60.0, seed: int = 42):
        cfg = DreamPlaceConfig(time_budget_s=time_budget_s, seed=seed)
        self._impl = DreamPlaceSeed(cfg)

    def place(self, benchmark: Benchmark) -> torch.Tensor:
        return self._impl.place(benchmark)
