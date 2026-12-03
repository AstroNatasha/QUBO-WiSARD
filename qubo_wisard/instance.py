"""Trained-WiSARD instances (cached) used by all experiments."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import DATASETS, load, split_encode
from .qubo import redundancy, utility
from .wisard import WiSARD, accuracy, choose_bleach

_REPO = Path(__file__).resolve().parents[1]
# inside the repository: <repo>/results/cache; installed from PyPI: ./results/cache
CACHE = (_REPO if (_REPO / "pyproject.toml").exists() else Path.cwd()) / "results" / "cache"


@dataclass
class Instance:
    name: str
    seed: int
    tuple_size: int
    bleach: int
    model: WiSARD
    rv: np.ndarray  # validation responses (N, C, R)
    yv: np.ndarray
    rt: np.ndarray  # test responses
    yt: np.ndarray
    Bte: np.ndarray
    U: np.ndarray  # statistics from train-LOO responses (default)
    rho: np.ndarray  # class-conditional redundancy (default)
    rho_p: np.ndarray  # plain Pearson redundancy (ablation)
    Uv: np.ndarray  # statistics from validation responses (ablation)
    rhov: np.ndarray

    @property
    def R(self):
        return self.rv.shape[2]

    @property
    def C(self):
        return self.rv.shape[1]

    def acc(self, mask=None, split="test"):
        r, y = (self.rt, self.yt) if split == "test" else (self.rv, self.yv)
        return accuracy(r, y, mask)


def get_instance(name: str, seed: int, tuple_size: int | None = None, keep_test_bits=True) -> Instance:
    tuple_size = tuple_size or DATASETS[name][3]
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}_s{seed}_a{tuple_size}.pkl"
    if f.exists():
        with open(f, "rb") as fh:
            return pickle.load(fh)
    X, y = load(name)
    (Btr, ytr), (Bva, yva), (Bte, yte) = split_encode(name, seed, X, y)
    m = WiSARD(tuple_size, int(y.max() + 1), seed=seed).fit(Btr, ytr)
    b, _ = choose_bleach(m, Bva, yva)
    rv = m.responses(Bva, b)
    rt = m.responses(Bte, b)
    rl = m.loo_responses(Btr, ytr, b)
    inst = Instance(name, seed, tuple_size, b, m, rv, yva, rt, yte, Bte if keep_test_bits else None,
                    utility(rl, ytr), redundancy(rl, ytr), redundancy(rl, mode="pearson"),
                    utility(rv, yva), redundancy(rv, yva))
    with open(f, "wb") as fh:
        pickle.dump(inst, fh)
    return inst
