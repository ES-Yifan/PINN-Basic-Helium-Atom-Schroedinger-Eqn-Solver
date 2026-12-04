import torch

from configs import Config
from pinn import train_pinn, psi_and_Hpsi
from visualisation import sample_after_solution, plot_results


def run_experiment(cfg=Config()):
    torch.manual_seed(cfg.seed)
    model, energy_hist = train_pinn(cfg)
    with torch.no_grad():
        x_mc, electrons, radial_pairs = sample_after_solution(model,cfg)

    # Evaluate Monte Carlo expectation value <E> away from float32 near-zero nodes
    psi_mc, H_psi_mc = psi_and_Hpsi(model, x_mc[:2500])
    mask = torch.abs(psi_mc) > 1e-6
    E_mc = (H_psi_mc[mask] / psi_mc[mask]).detach().mean().item()

    a1, a2 = model.alphas
    print(f"\nPINN E = {model.E.item():.6f} Ha | MC <E> = {E_mc:.6f} Ha | Exact value = {cfg.exact_energy}")
    print(f"Learned decay scales: alpha1 = {a1.item():.3f}, alpha2 = {a2.item():.3f}")

    plot_results(electrons, radial_pairs, energy_hist, reference=cfg.exact_energy)

if __name__ == "__main__":
    run_experiment()