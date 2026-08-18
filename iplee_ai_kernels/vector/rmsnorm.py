import tilelang
import torch
import triton
import triton.language as tl
from tilelang import language as T

from iplee_ai_kernels.backend import Backend


def _rms_norm_tilelang(hidden: int, dtype: T.dtype, eps: float = 1e-5):

    num_tokens = T.dynamic("num_tokens")

    @T.prim_func
    def kernel(
        x: T.Tensor[(num_tokens, hidden), dtype],
        weight: T.Tensor[(hidden,), dtype],
        out: T.Tensor[(num_tokens, hidden), dtype],
    ):
        with T.Kernel(num_tokens, threads=128) as pid:
            x_fp32 = T.alloc_fragment((hidden,), T.float32)
            square = T.alloc_fragment((hidden,), T.float32)
            sum_square = T.alloc_fragment((1,), T.float32)

            T.copy(x[pid, :], x_fp32)
            for i in T.Parallel(hidden):
                square[i] = x_fp32[i] * x_fp32[i]
            T.reduce_sum(square, sum_square)

            inv_rms = T.rsqrt(sum_square[0] / hidden + eps)
            for i in T.Parallel(hidden):
                out[pid, i] = T.cast(x_fp32[i] * inv_rms * weight[i], dtype)

    return tilelang.compile(kernel)


@triton.jit
def _rms_norm_triton_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    hidden,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden
    row = pid * hidden + offsets

    x = tl.load(x_ptr + row, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    y = x * inv_rms * weight
    tl.store(out_ptr + row, y, mask=mask)


@torch.no_grad()
def rms_norm_torch(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    inv_rms = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
    result = (x.float() * inv_rms * weight.float()).to(x.dtype)
    if out is None:
        return result
    out.copy_(result)
    return out


def rms_norm_tilelang(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    kernel = _rms_norm_tilelang(x.shape[-1], T.dtype(x.dtype), eps)
    if out is None:
        out = torch.empty_like(x)
    kernel(x, weight, out)
    return out


def rms_norm_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(x)
    grid = (x.shape[0],)
    _rms_norm_triton_kernel[grid](
        x,
        weight,
        out,
        x.shape[-1],
        eps,
        BLOCK_SIZE=triton.next_power_of_2(x.shape[-1]),
    )
    return out


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
    backend: Backend = Backend.TILELANG,
) -> torch.Tensor:
    backend = Backend(backend)
    if backend is Backend.TORCH:
        return rms_norm_torch(x, weight, eps, out)
    if backend is Backend.TILELANG:
        return rms_norm_tilelang(x, weight, eps, out)
    if backend is Backend.TRITON:
        return rms_norm_triton(x, weight, eps, out)
    raise ValueError(f"unsupported backend: {backend}")


class RmsNormTester:
    def benchmark_rms_norm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        warmup: int = 25,
        rep: int = 100,
    ) -> float:
        for _ in range(warmup):
            rms_norm(x, weight, backend=Backend.TILELANG)
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
        for start, end in zip(starts, ends):
            start.record()
            rms_norm(x, weight, backend=Backend.TILELANG)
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
        actual = rms_norm(x, weight, backend=Backend.TILELANG)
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
    print(RmsNormTester().check_rms_norm())
