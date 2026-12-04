import torch
from dataclasses import dataclass
from typing import Callable

import physical_defs
from reference_values import *

@dataclass(frozen=True)
class Config:
        # Neuro Network
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        hidden_dim = 64
        init_E = -2.4
        init_raw_alpha1 = 0.0 
        init_raw_delta_alpha = -0.2
                # Distinct positive decay rates (alpha2 > alpha1 > 0) prevent psi == 0 collapse
                # Initial alpha1 ~ 0.9; Initial alpha2 ~ 1.6
                # E Starts below the He+ ionization threshold (-2.0 Ha) in the bound-state sector

        # Training
        steps = 3500
        lr = 3e-3
        loss_function: Callable = physical_defs.rms_loss

        # Sampling
        batch_size = 512
        sample_distribution = torch.distributions.Gamma(3, 0.5)

        # Physics
        symmetry = -1 #+1: singlet; -1: triplet
        @property
        def exact_energy(self):
                return EXACT_ENERGIES[self.symmetry]

        # Monte Carlo Sampling
        n_walkers=4000
        burn_in=500
        n_snaps=6
        thin=25
        step_size=0.9

        # Misc
        seed = 42

