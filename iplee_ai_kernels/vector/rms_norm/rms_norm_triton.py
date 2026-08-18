import torch
import triton
import triton.language as tl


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


def rms_norm_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(x)
    _rms_norm_triton_kernel[(x.shape[0],)](
        x,
        weight,
        out,
        x.shape[-1],
        eps,
        BLOCK_SIZE=triton.next_power_of_2(x.shape[-1]),
    )
    return out
