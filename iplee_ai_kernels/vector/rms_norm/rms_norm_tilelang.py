import tilelang
import torch
from tilelang import language as T


@tilelang.autotune(
    configs=[
        {"BLOCK_K": _} for _ in (128, 256, 512, 1024, 2048, 4096)
    ],
)
@tilelang.jit
def _rms_norm_tilelang(
    M: int,
    K: int,
    dtype: T.dtype,
    eps: float = 1e-5,
    BLOCK_K: int = 1024,
):
    @T.prim_func
    def kernel(
        x: T.Tensor[(M, K), dtype],
        weight: T.Tensor[(K,), dtype],
        out: T.Tensor[(M, K), dtype],
    ):
        with T.Kernel(M, threads=128) as pid:
            x_fp32 = T.alloc_fragment((BLOCK_K,), T.float32)
            square = T.alloc_fragment((BLOCK_K,), T.float32)
            sum_square = T.alloc_fragment((1,), T.float32)
            tile_sum = T.alloc_fragment((1,), T.float32)

            T.clear(sum_square)
            for tile in T.Pipelined(T.ceildiv(K, BLOCK_K), num_stages=2):
                offset = tile * BLOCK_K
                T.copy(x[pid, offset : offset + BLOCK_K], x_fp32)
                for i in T.Parallel(BLOCK_K):
                    square[i] = x_fp32[i] * x_fp32[i]
                T.reduce_sum(square, tile_sum)
                sum_square[0] += tile_sum[0]

            inv_rms = T.rsqrt(sum_square[0] / K + eps)
            for tile in T.Pipelined(T.ceildiv(K, BLOCK_K), num_stages=2):
                offset = tile * BLOCK_K
                T.copy(x[pid, offset : offset + BLOCK_K], x_fp32)
                for i in T.Parallel(BLOCK_K):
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
