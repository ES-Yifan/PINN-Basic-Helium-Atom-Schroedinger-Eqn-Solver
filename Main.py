import torch

from configs import symmetry, exact_values, seed
from pinn import train_pinn, hamiltonian_psi
from visualisation import sample_after_solution, plot_results

torch.manual_seed(seed)

if __name__ == "__main__":
    model, energy_hist = train_pinn()
    with torch.no_grad():
        x_mc, electrons, radial_pairs = sample_after_solution(model)

    # Evaluate Monte Carlo expectation value <E> away from float32 near-zero nodes
    psi_mc, H_psi_mc = hamiltonian_psi(model, x_mc[:2500])
    mask = torch.abs(psi_mc) > 1e-6
    E_mc = (H_psi_mc[mask] / psi_mc[mask]).detach().mean().item()

    a1, a2 = model.alphas
    print(f"\nPINN E = {model.E.item():.6f} Ha | MC <E> = {E_mc:.6f} Ha | Exact value = {exact_values[symmetry]}")
    print(f"Learned decay scales: alpha1 = {a1.item():.3f} (inner 1s), alpha2 = {a2.item():.3f} (outer 2s)")

    plot_results(electrons, radial_pairs, energy_hist)