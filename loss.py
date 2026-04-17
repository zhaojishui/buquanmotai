import torch
import torch.nn.functional as F


def reconstruction_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mask_positions: torch.Tensor,
    loss_type: str = "mse",
) -> torch.Tensor:
    if mask_positions.sum() == 0:
        return recon.new_tensor(0.0)
    mask = mask_positions.unsqueeze(-1).float()
    if loss_type == "mse":
        diff = (recon - target) ** 2
    elif loss_type == "l1":
        diff = torch.abs(recon - target)
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")
    return (diff * mask).sum() / (mask.sum() * recon.size(-1) + 1e-8)


def task_loss(pred: torch.Tensor, labels: torch.Tensor, task_type: str = "regression") -> torch.Tensor:
    if task_type == "regression":
        if labels.dim() == 1:
            labels = labels.unsqueeze(-1)
        return F.mse_loss(pred, labels)
    return F.cross_entropy(pred, labels.long())
