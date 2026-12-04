import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

symmetry = -1 #+1: singlet; -1: triplet

exact_values = {+1: -2.903724, -1: -2.175229}

eps = 1e-8 #introduce eps to prevent zero-division

sample_distribution = torch.distributions.Gamma(3, 0.5)

seed = 42

init_values = {"E": torch.tensor(-2.4), "raw_alpha1": torch.tensor(0.0), "raw_delta_alpha": torch.tensor(-0.2)}

# Distinct positive decay rates (alpha2 > alpha1 > 0) prevent psi == 0 collapse
# Initial alpha1 ~ 0.9; Initial alpha2 ~ 1.6
# E Starts below the He+ ionization threshold (-2.0 Ha) in the bound-state sector



steps = 3500

batch_size = 512