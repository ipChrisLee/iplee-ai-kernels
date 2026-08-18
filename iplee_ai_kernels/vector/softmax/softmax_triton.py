import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_triton_kernel(x_ptr, out_ptr, hidden, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden
    row = pid * hidden + offsets
    x = tl.load(x_ptr + row, mask=mask, other=-float("inf")).to(tl.float32)
    x = x - tl.max(x, axis=0)
    probabilities = tl.exp(x)
    denominator = tl.sum(probabilities, axis=0)
    tl.store(out_ptr + row, probabilities / denominator, mask=mask)


def softmax_triton(x: torch.Tensor, dim: int = -1, out: torch.Tensor | None = None) -> torch.Tensor:
    if dim != x.ndim - 1:
        return torch.softmax(x, dim=dim, out=out)
    if out is None:
        out = torch.empty_like(x)
    x_2d = x.reshape(-1, x.shape[-1])
    out_2d = out.reshape_as(x_2d)
    _softmax_triton_kernel[(x_2d.shape[0],)](
        x_2d, out_2d, x_2d.shape[-1], BLOCK_SIZE=triton.next_power_of_2(x_2d.shape[-1])
    )
    return out
