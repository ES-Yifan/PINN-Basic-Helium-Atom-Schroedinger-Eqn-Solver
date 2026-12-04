import matplotlib.pyplot as plt
import numpy as np
import torch

from Configs import device, symmetry, exact_values, seed

torch.manual_seed(seed)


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
