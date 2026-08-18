import torch


@torch.no_grad()
def softmax_torch(
    x: torch.Tensor,
    dim: int = -1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    result = torch.softmax(x, dim=dim)
    if out is None:
        return result
    out.copy_(result)
    return out
