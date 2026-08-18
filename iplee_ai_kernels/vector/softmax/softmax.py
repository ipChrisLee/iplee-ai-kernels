import torch
from itertools import product

from iplee_ai_kernels.backend import Backend, get_default_backend
from iplee_ai_kernels.utils.tester import TesterAbc
from iplee_ai_kernels.vector.softmax.softmax_tilelang import softmax_tilelang
from iplee_ai_kernels.vector.softmax.softmax_torch import softmax_torch
from iplee_ai_kernels.vector.softmax.softmax_triton import softmax_triton


def softmax(
    x: torch.Tensor,
    dim: int = -1,
    out: torch.Tensor | None = None,
    backend: Backend | None = None,
) -> torch.Tensor:
    """Compute softmax along ``dim`` using the selected backend."""
    if x.ndim == 0:
        raise ValueError("softmax requires a tensor with at least one dimension")
    dim = dim if dim >= 0 else x.ndim + dim
    if dim < 0 or dim >= x.ndim:
        raise ValueError(f"dim={dim} is out of range for a {x.ndim}D tensor")
    if out is not None and out.shape != x.shape:
        raise ValueError(f"out shape {out.shape} does not match input shape {x.shape}")

    backend = get_default_backend() if backend is None else Backend(backend)
    if backend is Backend.TORCH:
        return softmax_torch(x, dim, out)
    if backend is Backend.TILELANG:
        return softmax_tilelang(x, dim, out)
    if backend is Backend.TRITON:
        return softmax_triton(x, dim, out)
    raise ValueError(f"unsupported backend: {backend}")


class SoftmaxTester(TesterAbc):
    def __init__(
        self,
        backend: Backend,
        *,
        M: int = 8192,
        K: int = 3584,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
    ):
        super().__init__(backend)
        self.M = M
        self.K = K
        self.dtype = dtype
        self.device = device

    def summary(self) -> str:
        return (
            f"softmax: backend={self.backend.value}, "
            f"shape=({self.M}, {self.K}), "
            f"dtype={self.dtype}, device={self.device}"
        )

    def benchmark(self, *, warmup: int = 25, rep: int = 100) -> dict[str, float]:
        x = torch.randn(self.M, self.K, device=self.device, dtype=self.dtype)
        torch_elapsed_us = self._benchmark_elapsed_us(
            lambda: softmax(x, backend=Backend.TORCH), warmup=warmup, rep=rep
        )
        backend_elapsed_us = self._benchmark_elapsed_us(
            lambda: softmax(x, backend=self.backend), warmup=warmup, rep=rep
        )
        return {
            "torch_elapsed_us": torch_elapsed_us,
            "backend_elapsed_us": backend_elapsed_us,
            "speedup": torch_elapsed_us / backend_elapsed_us,
        }

    def check(self) -> dict[str, float]:
        x = torch.randn(self.M, self.K, device=self.device, dtype=self.dtype)
        actual = softmax(x, backend=self.backend)
        expected = softmax(x, backend=Backend.TORCH)
        atol, rtol = ((2e-2, 2e-2) if self.dtype == torch.bfloat16 else (1e-3, 1e-3))
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        diff = (actual.float() - expected.float()).abs()
        denominator = expected.float().abs().clamp_min(1e-12)
        return {
            "max_abs_error": diff.max().item(),
            "max_rel_error": (diff / denominator).max().item(),
            "mean_abs_error": diff.mean().item(),
        }


if __name__ == "__main__":
    for backend, M, K, dtype in product(
        [Backend.TILELANG, Backend.TRITON],
        [8192],
        [3584],
        [torch.bfloat16],
    ):
        tester = SoftmaxTester(
            backend,
            M=M,
            K=K,
            dtype=dtype,
        )
        print(tester.summary())
        print(tester.check())
        print(tester.benchmark())
