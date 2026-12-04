import torch
import torch.nn as nn

from configs import device, symmetry, sample_distribution, seed, init_values, steps, batch_size
from misc import non_zero_radii, softplus_alphas
from physical_defs import decay_ansatz_u, symmetry_ansatz_psi, rms_loss, H_psi

torch.manual_seed(seed)

class HeliumPINN(nn.Module):

    def __init__(self, hidden_dim=64):
        super().__init__()
        # Bounded Tanh MLP learns nuclear cusps, screening, and singlet/triplet correlation
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        self.raw_alpha1 = nn.Parameter(init_values["raw_alpha1"])  
        self.raw_delta_alpha = nn.Parameter(init_values["raw_delta_alpha"])
        self.E = nn.Parameter(init_values["E"])

    def forward(self, x):
        self.alphas = softplus_alphas(self.raw_alpha1, self.raw_delta_alpha)

        ansatz_u = decay_ansatz_u(self.alphas, self.net)

        psi = symmetry_ansatz_psi(ansatz_u, symmetry, *non_zero_radii(x))

        return psi


def sample_collocation(n, device):
    """Sample 6D collocation points"""
    gamma_dist = sample_distribution
    coords = []
    for _ in range(2):
        r = gamma_dist.sample((n, 1)).to(device)
        direction = torch.randn(n, 3, device=device)
        direction = direction / (torch.linalg.norm(direction, dim=-1, keepdim=True) + 1e-12)
        coords.append(r * direction)
    return torch.cat(coords, dim=-1)


def hamiltonian_psi(model, x):
    """Compute psi and H*psi"""
    x = x.detach().requires_grad_(True)
    psi = model(x)

    grad_psi = torch.autograd.grad(psi.sum(), x, create_graph=True)[0]
    lap_psi = torch.zeros_like(psi)
    for k in range(6):
        lap_psi = lap_psi + torch.autograd.grad(
            grad_psi[:, k].sum(), x, create_graph=True
        )[0][:, k]

    return psi, H_psi(psi, lap_psi, *non_zero_radii(x))

def train_pinn(steps=steps, batch_size=batch_size, lr=3e-3, loss_function = rms_loss):
    """Train with RMS-normalized Huber PDE residual to handle the nodal surface safely."""
    model = HeliumPINN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    energy_hist = []

    for step in range(steps):
        optimizer.zero_grad()

        x = sample_collocation(batch_size, device)

        loss = loss_function(*hamiltonian_psi(model, x), model.E)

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



