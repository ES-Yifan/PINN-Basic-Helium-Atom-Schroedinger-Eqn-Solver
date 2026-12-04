import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

symmetry = -1 #+1: singlet; -1: triplet

exact_values = {+1: -2.903724, -1: -2.175229}

eps = 1e-8

sample_distribution = torch.distributions.Gamma(3, 0.5)


def non_zero_radii(x):
    """avoid overflow when diving by r"""
    r1 = torch.sqrt((x[:, :3] ** 2).sum(dim=-1) + eps)
    r2 = torch.sqrt((x[:, 3:] ** 2).sum(dim=-1) + eps)
    r12 = torch.sqrt(((x[:, :3] - x[:, 3:]) ** 2).sum(dim=-1) + eps)

    return r1, r2, r12

def softplus_alphas(raw_alpha1, raw_delta):
    alpha1 = F.softplus(raw_alpha1) + 0.2
    alpha2 = alpha1 + F.softplus(raw_delta) + 0.1
    return alpha1, alpha2

class HeliumPINN(nn.Module):
    """ansatz psi(r1, r2) = pm psi(r2, r1) for Helium"""

    def __init__(self, hidden_dim=64):
        super().__init__()
        # Bounded Tanh MLP learns nuclear cusps, screening, and triplet correlation
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        # Distinct positive decay rates (alpha2 > alpha1 > 0) prevent psi == 0 collapse
        self.raw_alpha1 = nn.Parameter(torch.tensor(0.0))  # Initial alpha1 ~ 0.9
        self.raw_delta_alpha = nn.Parameter(torch.tensor(-0.2))  # Initial alpha2 ~ 1.6
        # Start below the He+ ionization threshold (-2.0 Ha) in the bound-state sector
        self.E = nn.Parameter(torch.tensor(-2.4))

    def ansatz_u(self, alphas, ra, rb, rab):
        network_input = torch.stack([ra, rb, rab], dim=-1)
        u = -alphas[0] * ra - alphas[1] * rb + self.net(network_input).squeeze(-1)
        return u


    def forward(self, x):
        r1, r2, r12 = non_zero_radii(x)
        self.alphas = softplus_alphas(self.raw_alpha1, self.raw_delta_alpha)

        # Considering symmetry/antisymmetry by swaping r1 and r2
        u12 = self.ansatz_u(self.alphas, r1, r2, r12)
        u21 = self.ansatz_u(self.alphas, r2, r1, r12)
        psi = torch.exp(u12) + symmetry * torch.exp(u21)

        return psi


def sample_collocation(n, device):
    """Sample 6D collocation points with a wider Gamma(1.5, 0.5) profile for the 2s halo."""
    gamma_dist = sample_distribution
    coords = []
    for _ in range(2):
        r = gamma_dist.sample((n, 1)).to(device)
        direction = torch.randn(n, 3, device=device)
        direction = direction / (torch.linalg.norm(direction, dim=-1, keepdim=True) + 1e-12)
        coords.append(r * direction)
    return torch.cat(coords, dim=-1)


def hamiltonian_psi(model, x):
    """Compute psi and H*psi = (-0.5 * laplacian + V) * psi without dividing by psi."""
    x = x.detach().requires_grad_(True)
    psi = model(x)

    grad_psi = torch.autograd.grad(psi.sum(), x, create_graph=True)[0]
    lap_psi = torch.zeros_like(psi)
    for k in range(6):
        lap_psi = lap_psi + torch.autograd.grad(
            grad_psi[:, k].sum(), x, create_graph=True
        )[0][:, k]


    r1, r2, r12 = non_zero_radii(x)

    V = -2.0 / r1 - 2.0 / r2 + 1.0 / r12

    H_psi = -0.5 * lap_psi + V * psi
    return psi, H_psi


def train_pinn(steps=3500, batch_size=512, lr=3e-3):
    """Train with RMS-normalized Huber PDE residual to handle the nodal surface safely."""
    model = HeliumPINN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    energy_hist = []

    for step in range(steps):
        x = sample_collocation(batch_size, device)
        psi, H_psi = hamiltonian_psi(model, x)

        # Normalize by batch RMS(psi) for scale invariance and zero-division safety at nodes
        rms = torch.sqrt(torch.mean(psi**2) + eps)
        residual = (H_psi - model.E * psi) / rms
        loss = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=5.0)

        optimizer.zero_grad()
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


@torch.no_grad()
def sample_after_solution(model, n_walkers=4000, burn_in=500, n_snaps=6, thin=25, step_size=0.9):
    """Vectorized Metropolis-Hastings sampler drawing from |psi(r1, r2)|^2."""
    x = 2.0 * torch.randn(n_walkers, 6, device=device)
    log_p = 2.0 * torch.log(torch.abs(model(x)) + 1e-12)
    clouds, radial_pairs = [], []

    for step in range(burn_in + n_snaps * thin):
        x_prop = x + step_size * torch.randn_like(x)
        log_p_prop = 2.0 * torch.log(torch.abs(model(x_prop)) + 1e-12)
        accept = torch.log(torch.rand_like(log_p)) < (log_p_prop - log_p)
        x = torch.where(accept.unsqueeze(-1), x_prop, x)
        log_p = torch.where(accept, log_p_prop, log_p)

        if step >= burn_in and (step - burn_in) % thin == 0:
            x_np = x.cpu().numpy()
            clouds.append(np.concatenate([x_np[:, :3], x_np[:, 3:]], axis=0))
            r1_s = np.linalg.norm(x_np[:, :3], axis=-1)
            r2_s = np.linalg.norm(x_np[:, 3:], axis=-1)
            radial_pairs.append(np.stack([r1_s, r2_s], axis=-1))

    return x, np.concatenate(clouds, axis=0), np.concatenate(radial_pairs, axis=0)


def plot_results(electrons, radial_pairs, energy_hist):
    """Visualize 3D 1s2s cloud, (r1, r2) nodal line, and triplet energy convergence."""
    fig = plt.figure(figsize=(15.5, 4.8))

    # 1. 3D electron cloud showing dense 1s core + diffuse 2s outer halo
    pts = electrons[:9000]
    radii = np.linalg.norm(pts, axis=-1)
    ax1 = fig.add_subplot(131, projection="3d")
    sc = ax1.scatter(
        pts[:, 0], pts[:, 1], pts[:, 2],
        c=radii, cmap="plasma_r", s=2, alpha=0.35, vmin=0, vmax=6.0
    )
    ax1.scatter([0], [0], [0], color="white", edgecolor="black", s=40, label="Nucleus")
    ax1.set(xlim=(-6, 6), ylim=(-6, 6), zlim=(-6, 6), xlabel="x (Bohr)", ylabel="y (Bohr)", zlabel="z (Bohr)")
    ax1.set_title("3D He Electron Cloud (1s2s ³S)")
    fig.colorbar(sc, ax=ax1, shrink=0.6, label="Radius r (Bohr)")

    # 2. Joint radial density P(r1, r2) highlighting node r1 = r2
    ax2 = fig.add_subplot(132)
    ax2.hist2d(radial_pairs[:, 0], radial_pairs[:, 1], bins=90, range=[[0, 8], [0, 8]], cmap="inferno")
    ax2.plot([0, 8], [0, 8], color="cyan", ls="--", lw=1.2, alpha=0.8, label="Node r1 = r2")
    ax2.set_aspect("equal")
    ax2.set(xlabel="r1 (Bohr)", ylabel="r2 (Bohr)", title="Joint Radial Density P(r1, r2)")
    ax2.legend()

    # 3. Ground-state energy convergence
    ax3 = fig.add_subplot(133)
    ax3.plot(energy_hist, lw=1.8, label="PINN Energy E")
    ax3.axhline(exact_values[symmetry], color="crimson", ls="--", lw=1.5, label=f"Exact value = {exact_values[symmetry]}")
    ax3.axhline(-2.0, color="gray", ls=":", lw=1.2, label="He+ Threshold (-2.0 Ha)")
    ax3.set(xlabel="Training Step", ylabel="Energy (Hartree)", title="Eigenvalue Convergence")
    ax3.legend()
    ax3.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    model, energy_hist = train_pinn()
    x_mc, electrons, radial_pairs = sample_after_solution(model)

    # Evaluate Monte Carlo expectation value <E> away from float32 near-zero nodes
    psi_mc, H_psi_mc = hamiltonian_psi(model, x_mc[:2500])
    mask = torch.abs(psi_mc) > 1e-6
    E_mc = (H_psi_mc[mask] / psi_mc[mask]).detach().mean().item()

    a1, a2 = model.alphas
    print(f"\nPINN E = {model.E.item():.6f} Ha | MC <E> = {E_mc:.6f} Ha | Exact value = {exact_values[symmetry]}")
    print(f"Learned decay scales: alpha1 = {a1.item():.3f} (inner 1s), alpha2 = {a2.item():.3f} (outer 2s)")

    plot_results(electrons, radial_pairs, energy_hist)