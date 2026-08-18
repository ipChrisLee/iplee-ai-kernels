import tilelang
import torch
from tilelang import language as T


@tilelang.autotune(
    configs=[
        {"BLOCK_HIDDEN": block_hidden}
        for block_hidden in (128, 256, 512, 1024, 2048, 4096)
    ],
)
@tilelang.jit
def _rms_norm_tilelang(
    num_tokens: int,
    hidden: int,
    dtype: T.dtype,
    eps: float = 1e-5,
    BLOCK_HIDDEN: int = 1024,
):
    @T.prim_func
    def kernel(
        x: T.Tensor[(num_tokens, hidden), dtype],
        weight: T.Tensor[(hidden,), dtype],
        out: T.Tensor[(num_tokens, hidden), dtype],
    ):
        with T.Kernel(num_tokens, threads=128) as pid:
            x_fp32 = T.alloc_fragment((BLOCK_HIDDEN,), T.float32)
            square = T.alloc_fragment((BLOCK_HIDDEN,), T.float32)
            sum_square = T.alloc_fragment((1,), T.float32)
            tile_sum = T.alloc_fragment((1,), T.float32)

            T.clear(sum_square)
            for tile in T.Pipelined(T.ceildiv(hidden, BLOCK_HIDDEN), num_stages=2):
                offset = tile * BLOCK_HIDDEN
                T.copy(x[pid, offset : offset + BLOCK_HIDDEN], x_fp32)
                for i in T.Parallel(BLOCK_HIDDEN):
                    square[i] = x_fp32[i] * x_fp32[i]
                T.reduce_sum(square, tile_sum)
                sum_square[0] += tile_sum[0]

            inv_rms = T.rsqrt(sum_square[0] / hidden + eps)
            for tile in T.Pipelined(T.ceildiv(hidden, BLOCK_HIDDEN), num_stages=2):
                offset = tile * BLOCK_HIDDEN
                T.copy(x[pid, offset : offset + BLOCK_HIDDEN], x_fp32)
                for i in T.Parallel(BLOCK_HIDDEN):
                    out[pid, offset + i] = T.cast(
                        x_fp32[i] * inv_rms * weight[offset + i], dtype
                    )

    return kernel


def rms_norm_tilelang(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    kernel = _rms_norm_tilelang(x.shape[0], x.shape[-1], T.dtype(x.dtype), eps)
    if out is None:
        out = torch.empty_like(x)
    kernel(x, weight, out)
    return out
