"""Dataset loading (OpenML) and binarisation configuration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .wisard import GaussianThermometer, SimpleThreshold

_REPO = Path(__file__).resolve().parents[1]
# inside the repository: <repo>/data; installed from PyPI: ./data
DATA_HOME = (_REPO if (_REPO / "pyproject.toml").exists() else Path.cwd()) / "data"

# name: (openml id, encoder kind, thermometer bits, tuple size, max samples)
DATASETS = {
    "letter":    (6,     "gauss", 20, 20, None),
    "pendigits": (32,    "gauss", 20, 20, None),
    "satimage":  (182,   "gauss", 10, 15, None),
    "segment":   (36,    "gauss", 16, 16, None),
    "vehicle":   (54,    "gauss", 16, 12, None),
    "optdigits": (28,    "gauss",  8, 16, None),
    "spambase":  (44,    "gauss",  8, 16, None),
    "mnist":     (554,   "pixel",  1, 28, 30000),
    "fashion":   (40996, "pixel",  2, 49, 30000),
}


def load(name: str):
    did = DATASETS[name][0]
    cache = DATA_HOME / f"{name}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["X"], z["y"]
    try:
        X, y = fetch_openml(data_id=did, return_X_y=True, as_frame=True, data_home=DATA_HOME, parser="auto")
    except TypeError:
        X, y = fetch_openml(data_id=did, return_X_y=True, as_frame=True, data_home=DATA_HOME, parser="liac-arff")
    X = X.apply(lambda s: s.cat.codes if s.dtype.name == "category" else s).to_numpy(np.float64)
    X = np.nan_to_num(X)
    y = LabelEncoder().fit_transform(np.asarray(y).astype(str))
    np.savez_compressed(cache, X=X, y=y)
    return X, y


def split_encode(name: str, seed: int, X=None, y=None, therm_bits=None):
    """Stratified 60/20/20 split, encoder fitted on the training part."""
    _, kind, bits, _, max_n = DATASETS[name]
    bits = therm_bits or bits
    if X is None:
        X, y = load(name)
    if max_n and len(X) > max_n:
        X, _, y, _ = train_test_split(X, y, train_size=max_n, stratify=y, random_state=seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.25, stratify=ytr, random_state=seed)
    enc = GaussianThermometer(bits) if kind == "gauss" else SimpleThreshold(bits)
    enc.fit(Xtr)
    return (enc.transform(Xtr), ytr), (enc.transform(Xva), yva), (enc.transform(Xte), yte)
