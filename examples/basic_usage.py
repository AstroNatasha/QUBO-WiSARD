"""Prune a WiSARD classifier with QUBO-WiSARD (scikit-learn digits, 22 RAM nodes per class)."""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from qubo_wisard.qubo import RamSelectionQUBO, redundancy, solve, utility
from qubo_wisard.wisard import GaussianThermometer, WiSARD, accuracy, choose_bleach

X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
Xva, Xte, yva, yte = train_test_split(Xte, yte, test_size=0.5, stratify=yte, random_state=0)

enc = GaussianThermometer(bits=8).fit(Xtr)  # 64 features x 8 bits = 512 input bits
Btr, Bva, Bte = (enc.transform(Z) for Z in (Xtr, Xva, Xte))
model = WiSARD(tuple_size=24, num_classes=10, seed=0).fit(Btr, ytr)  # 22 RAM nodes per class
bleach, _ = choose_bleach(model, Bva, yva)

# QUBO statistics from exact leave-one-out responses on the training set
loo = model.loo_responses(Btr, ytr, bleach)
U, rho = utility(loo, ytr), redundancy(loo, ytr)

kappa = 0.4
k = max(1, int(np.floor(kappa * model.num_rams)))
mask = np.stack([solve(RamSelectionQUBO(U[c], rho[c], k, beta=1.0, lam=2.0))[0] for c in range(10)])

resp = model.responses(Bte, bleach)
print(f"RAM nodes kept: {mask.sum(1).tolist()} of {model.num_rams}")
print(f"test accuracy, full network:   {accuracy(resp, yte):.3f}")
print(f"test accuracy, pruned network: {accuracy(resp, yte, mask):.3f}")
