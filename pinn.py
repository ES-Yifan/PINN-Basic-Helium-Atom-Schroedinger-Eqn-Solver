import torch
import torch.nn as nn

from reference_values import *
from algebra import non_zero_radii, softplus_alphas, laplacian
from physical_defs import decay_ansatz_u, symmetry_ansatz_psi, rms_loss, H_psi


class HeliumPINN(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.symmetry = cfg.symmetry

        # Bounded Tanh MLP learns nuclear cusps, screening, and singlet/triplet correlation
        self.net = nn.Sequential(
            nn.Linear(3, cfg.hidden_dim),
            nn.Tanh(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.Tanh(),
            nn.Linear(cfg.hidden_dim, 1),
        )

        self.raw_alpha1 = nn.Parameter(torch.tensor(cfg.init_raw_alpha1))  
        self.raw_delta_alpha = nn.Parameter(torch.tensor(cfg.init_raw_delta_alpha))
        self.E = nn.Parameter(torch.tensor(cfg.init_E))
        
    
    @property
    def alphas(self):
        return softplus_alphas(self.raw_alpha1, self.raw_delta_alpha)

    def forward(self, x):
        ansatz_u = decay_ansatz_u(self.alphas, self.net)
        psi = symmetry_ansatz_psi(ansatz_u, self.symmetry, *non_zero_radii(x))
        return psi



def sample_collocation(cfg):
    """Sample 6D collocation points"""
    coords = []
    for _ in range(2):
        r = cfg.sample_distribution.sample((cfg.batch_size,1)).to(cfg.device)
        direction = torch.randn(cfg.batch_size, 3, device=cfg.device)
        direction = direction / (torch.linalg.norm(direction, dim=-1, keepdim=True) + EPS)
        coords.append(r * direction)
    return torch.cat(coords, dim=-1)


def psi_and_Hpsi(model, x):
    """Compute psi and H*psi"""
    x = x.detach().requires_grad_(True)
    psi = model(x)

    lap_psi = laplacian(psi,x)

    return psi, H_psi(psi, lap_psi, *non_zero_radii(x))

def train_pinn(cfg):
    """Train with RMS-normalized Huber PDE residual to handle the nodal surface safely."""
    model = HeliumPINN(cfg).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.steps)
    energy_hist = []

    for step in range(cfg.steps):
        optimizer.zero_grad()

        x = sample_collocation(cfg)

        loss = cfg.loss_function(*psi_and_Hpsi(model, x), model.E)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        energy_hist.append(model.E.item())
        if step % 500 == 0:
            a1, a2 = model.alphas
            print(
                f"Step {step:4d} | Norm Residual: {loss.item():.6f} | "
                f"E: {model.E.item():.6f} Ha | alpha1: {a1.item():.2f}, alpha2: {a2.item():.2f}"
            )

    return model, energy_hist



