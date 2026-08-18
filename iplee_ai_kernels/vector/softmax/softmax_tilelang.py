import tilelang
import torch
from tilelang import language as T


@tilelang.autotune(
    configs=[{"BLOCK_K": _} for _ in (128, 256, 512, 1024, 2048, 4096)]
)
@tilelang.jit
def _softmax_tilelang(M: int, K: int, dtype: T.dtype, BLOCK_K: int = 1024):
    @T.prim_func
    def kernel(
        x: T.Tensor[(M, K), dtype],
        out: T.Tensor[(M, K), dtype],
    ):
        with T.Kernel(M, threads=128) as pid:
            values = T.alloc_fragment((BLOCK_K,), T.float32)
            shifted = T.alloc_fragment((BLOCK_K,), T.float32)
            maximum = T.alloc_fragment((1,), T.float32)
            denominator = T.alloc_fragment((1,), T.float32)
            tile_sum = T.alloc_fragment((1,), T.float32)

            T.clear(maximum)
            maximum[0] = -float("inf")
            for tile in T.Pipelined(T.ceildiv(K, BLOCK_K), num_stages=2):
                offset = tile * BLOCK_K
                T.copy(x[pid, offset : offset + BLOCK_K], values)
                for i in T.Parallel(BLOCK_K):
                    shifted[i] = T.if_then_else(offset + i < K, values[i], -float("inf"))
                T.reduce_max(shifted, tile_sum)
                maximum[0] = T.max(maximum[0], tile_sum[0])

            T.clear(denominator)
            for tile in T.Pipelined(T.ceildiv(K, BLOCK_K), num_stages=2):
                offset = tile * BLOCK_K
                T.copy(x[pid, offset : offset + BLOCK_K], values)
                for i in T.Parallel(BLOCK_K):
                    shifted[i] = T.exp(values[i] - maximum[0])
                T.reduce_sum(shifted, tile_sum)
                denominator[0] += tile_sum[0]
                for i in T.Parallel(BLOCK_K):
                    if offset + i < K:
                        out[pid, offset + i] = T.cast(shifted[i] / denominator[0], dtype)

    return kernel


def softmax_tilelang(x: torch.Tensor, dim: int = -1, out: torch.Tensor | None = None) -> torch.Tensor:
    if dim != x.ndim - 1:
        return torch.softmax(x, dim=dim, out=out)
    if out is None:
        out = torch.empty_like(x)
    x_2d = x.reshape(-1, x.shape[-1])
    out_2d = out.reshape_as(x_2d)
    _softmax_tilelang(x_2d.shape[0], x_2d.shape[1], T.dtype(x.dtype))(x_2d, out_2d)
    return out
