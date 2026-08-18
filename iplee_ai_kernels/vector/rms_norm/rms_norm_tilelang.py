import tilelang
import torch
from tilelang import language as T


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
