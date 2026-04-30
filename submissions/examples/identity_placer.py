"""Identity placer: returns the benchmark's own initial positions unchanged.

Used to verify proxy cost evaluation matches TILOS reference numbers
recorded in initial.plc headers.
"""

import torch


class IdentityPlacer:
    def place(self, benchmark) -> torch.Tensor:
        return benchmark.macro_positions.clone()
