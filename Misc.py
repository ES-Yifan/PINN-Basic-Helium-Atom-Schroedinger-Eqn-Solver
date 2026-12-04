import torch
import torch.nn.functional as F

from Configs import eps


def non_zero_radii(x):
    """Avoid zero-division by r"""
    r1 = torch.sqrt((x[:, :3] ** 2).sum(dim=-1) + eps)
    r2 = torch.sqrt((x[:, 3:] ** 2).sum(dim=-1) + eps)
    r12 = torch.sqrt(((x[:, :3] - x[:, 3:]) ** 2).sum(dim=-1) + eps)

    return r1, r2, r12

def softplus_alphas(raw_alpha1, raw_delta):
    """Ensure distinct positive decay rates (alpha2 > alpha1 > 0) prevent psi == 0 collapse"""
    alpha1 = F.softplus(raw_alpha1) + 0.2
    alpha2 = alpha1 + F.softplus(raw_delta) + 0.1
    return alpha1, alpha2