from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import torch

from iplee_ai_kernels.backend import Backend


class TesterAbc(ABC):
    def __init__(self, backend: Backend):
        self.backend = Backend(backend)

    @staticmethod
    def _benchmark_elapsed_us(
        fn: Callable[[], Any],
        *,
        warmup: int,
        rep: int,
    ) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
        for start, end in zip(starts, ends):
            start.record()
            fn()
            end.record()
        torch.cuda.synchronize()

        elapsed_ms = [start.elapsed_time(end) for start, end in zip(starts, ends)]
        return float(torch.tensor(elapsed_ms).median() * 1_000.0)

    @abstractmethod
    def benchmark(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        raise NotImplementedError

    @abstractmethod
    def check(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        raise NotImplementedError
