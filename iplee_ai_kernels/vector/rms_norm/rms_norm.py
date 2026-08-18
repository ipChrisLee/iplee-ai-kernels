import torch

from iplee_ai_kernels.backend import Backend, get_default_backend
from iplee_ai_kernels.vector.rms_norm.rms_norm_tilelang import rms_norm_tilelang
from iplee_ai_kernels.vector.rms_norm.rms_norm_triton import rms_norm_triton
from iplee_ai_kernels.vector.rms_norm.rms_norm_torch import rms_norm_torch


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
    backend: Backend | None = None,
) -> torch.Tensor:
    backend = get_default_backend() if backend is None else Backend(backend)
    if backend is Backend.TORCH:
        return rms_norm_torch(x, weight, eps, out)
    if backend is Backend.TILELANG:
        return rms_norm_tilelang(x, weight, eps, out)
    if backend is Backend.TRITON:
        return rms_norm_triton(x, weight, eps, out)
    raise ValueError(f"unsupported backend: {backend}")


class RmsNormTester:
    def __init__(self, backend: Backend):
        self.backend = Backend(backend)

    def benchmark_rms_norm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        warmup: int = 25,
        rep: int = 100,
    ) -> float:
        for _ in range(warmup):
            rms_norm(x, weight, backend=self.backend)
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
        for start, end in zip(starts, ends):
            start.record()
            rms_norm(x, weight, backend=self.backend)
            end.record()
        torch.cuda.synchronize()
        elapsed_us = torch.tensor(
            [s.elapsed_time(e) for s, e in zip(starts, ends)]
        ).median() * 1_000.0
        return float(elapsed_us)

    def check_rms_norm(
        self,
        tokens: int = 8,
        hidden: int = 128,
        dtype: torch.dtype = torch.float16,
    ) -> dict[str, float]:
        x = torch.randn(tokens, hidden, device="cuda", dtype=dtype)
        weight = torch.randn(hidden, device="cuda", dtype=dtype)
        actual = rms_norm(x, weight, backend=self.backend)
        expected = rms_norm(x, weight, backend=Backend.TORCH)
        atol, rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-3, 1e-3)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

        diff = (actual.float() - expected.float()).abs()
        denominator = expected.float().abs().clamp_min(1e-12)
        return {
            "max_abs_error": diff.max().item(),
            "max_rel_error": (diff / denominator).max().item(),
            "mean_abs_error": diff.mean().item(),
        }


if __name__ == "__main__":
    print(RmsNormTester(Backend.TILELANG).check_rms_norm())
