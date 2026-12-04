import torch

# Neuro Network
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
hidden_dim = 64
init_values = {"E": -2.4, 
               "raw_alpha1": 0.0, 
               "raw_delta_alpha": -0.2}

        # Distinct positive decay rates (alpha2 > alpha1 > 0) prevent psi == 0 collapse
        # Initial alpha1 ~ 0.9; Initial alpha2 ~ 1.6
        # E Starts below the He+ ionization threshold (-2.0 Ha) in the bound-state sector


# Training
steps = 3500
lr=3e-3

# Sampling
batch_size = 512
sample_distribution = torch.distributions.Gamma(3, 0.5)

# Physics
symmetry = -1 #+1: singlet; -1: triplet
exact_values = {+1: -2.903724, -1: -2.175229} # Reference value

# Misc
seed = 42
eps = 1e-8 #introduce eps to prevent zero-division
