import torch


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
