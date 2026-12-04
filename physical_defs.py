import torch
import torch.nn.functional as F

from reference_values import *


def decay_ansatz_u(alphas, NN):
    """Logarithm of psi. use -alpha*r factor to achieve bound conditions at infitity"""
    def ansatz_u(ra, rb, rab):
        network_input = torch.stack([ra, rb, rab], dim=-1)
        u = -alphas[0] * ra - alphas[1] * rb + NN(network_input).squeeze(-1)
        return u
    return ansatz_u

def symmetry_ansatz_psi(ansatz_u, symmetry, r1, r2, r12):
    """Considering symmetry/antisymmetry by swaping r1 and r2, to achieve ansatz psi(r1, r2) = pm psi(r2, r1) for Helium"""
    u12 = ansatz_u(r1, r2, r12)
    u21 = ansatz_u(r2, r1, r12)
    psi = torch.exp(u12) + symmetry * torch.exp(u21)
    return psi

def H_psi(psi, lap_psi, r1, r2, r12):
    """Hamiltonian of a Helium atom"""
    V = -2.0 / r1 - 2.0 / r2 + 1.0 / r12

    Hpsi = -0.5 * lap_psi + V * psi

    return Hpsi


def rms_loss(psi, Hpsi, E, eps=EPS):
    """Normalize by batch RMS(psi) for scale invariance and zero-division safety at nodes"""
    rms = torch.sqrt(torch.mean(psi**2) + eps)
    residual = (Hpsi - E * psi) / rms
    loss = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=5.0)

    return loss