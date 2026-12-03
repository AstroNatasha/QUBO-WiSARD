#!/usr/bin/env python3
"""
QUBO → Ising conversion for the QUBO-WiSARD model.

Mathematical derivation
-----------------------
Substitution  x_i = (1 + s_i) / 2  for s_i ∈ {−1, +1}:

    E(x) = Σᵢ Qᵢᵢ xᵢ  +  Σᵢ<ⱼ Qᵢⱼ xᵢ xⱼ

becomes the Ising Hamiltonian:

    H(s) = −Σᵢ hᵢ sᵢ  −  Σᵢ<ⱼ Jᵢⱼ sᵢ sⱼ  +  C

with parameters derived as:

    Jᵢⱼ = −Qᵢⱼ / 4                            (coupling, upper-triangular)
    hᵢ  = −Qᵢᵢ / 2  −  (1/4) Σⱼ≠ᵢ Q̄ᵢⱼ     (local field)
    C   =  Σᵢ Qᵢᵢ/2  +  Σᵢ<ⱼ Qᵢⱼ/4          (energy offset)

where Q̄ᵢⱼ = Q[min(i,j), max(i,j)] is the upper-triangular coefficient.

For our QUBO (Qᵢⱼ = β·Rᵢⱼ + 2λ, Qᵢᵢ = −α·Uᵢ + λ(1−2k)):

    Jᵢⱼ = −(β·Rᵢⱼ + 2λ)/4            ← always ≤ −λ/2 < 0 (antiferromagnetic)
    hᵢ  = (α·Uᵢ)/2 + λ(2k−n)/2
           − (β/4)·Σⱼ≠ᵢ Rᵢⱼ          ← class-specific, utility-driven

Key structural results:
    • J is CLASS-INDEPENDENT — the Ising graph topology and coupling weights
      depend only on R (redundancy) and λ (cardinality weight), shared across
      all 10 digit classes.
    • h is CLASS-SPECIFIC — encodes the discriminative utility U[c] for each
      class, providing the class-specific "bias" on each RAM spin.
    • All Jᵢⱼ < 0: the system is a UNIFORMLY ANTIFERROMAGNETIC Ising model.
    • Frustration ratio = 100%: every triangle in the K_n graph is frustrated
      (product of three negative couplings is negative).

Usage (as a script)
-------------------
    python analysis/qubo_to_ising.py
    python analysis/qubo_to_ising.py --seed 1 --fresh

This runs the minimal pipeline (WiSARD training + U/R computation) for one
seed, builds the QUBO for all 10 classes, converts to Ising, computes
statistics, and saves to  results/ising/ising_analysis.npz.

Usage (as a module)
-------------------
    from qubo_to_ising import qubo_dict_to_ising, ising_statistics
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from sklearn.model_selection import train_test_split

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from qubo_wizard.activation import build_activation_tensor
from qubo_wizard.qubo import build_qubo_matrix
from qubo_wizard.redundancy import compute_redundancy_matrix
from qubo_wizard.utility import compute_margin_utility
from qubo_wizard.wisard import WiSARD

_ISING_DIR = _ROOT / "results" / "ising"
_ISING_NPZ = _ISING_DIR / "ising_analysis.npz"


# ──────────────────────────────────────────────────────────────────
# Core conversion: QUBO dict → Ising (h, J, C)
# ──────────────────────────────────────────────────────────────────

def qubo_dict_to_ising(
    Q: dict[tuple[int, int], float],
    num_vars: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Convert a QUBO coefficient dict to Ising (h, J, offset).

    Derivation:
        x_i = (1 + s_i) / 2
        J_{ij} = -Q_{ij} / 4           (off-diagonal, i < j)
        h_i    = -Q_{ii}/2 - (1/4) * sum_{j≠i} Q̄_{ij}
        C      = sum_i Q_{ii}/2 + sum_{i<j} Q_{ij}/4

    Parameters
    ----------
    Q : dict {(i, i): Qii, (i, j): Qij}
        QUBO coefficients, upper-triangular off-diagonal convention.
    num_vars : int
        Total number of binary variables.

    Returns
    -------
    h : ndarray [num_vars]
        Local fields (Ising bias terms). Positive hᵢ favours sᵢ = +1 (RAM selected).
    J : ndarray [num_vars, num_vars]
        Full symmetric coupling matrix. J[i,j] = J[j,i] = -Q[i,j]/4 for i≠j.
        J[i,i] = 0 (no self-interaction).
    offset : float
        Constant energy shift C. Does not affect the argmin.
    """
    n = num_vars
    diag     = np.zeros(n, dtype=np.float64)
    J        = np.zeros((n, n), dtype=np.float64)
    row_qsum = np.zeros(n, dtype=np.float64)
    offset   = 0.0

    for (r, s), v in Q.items():
        if r == s:
            diag[r]  = v
            offset  += v / 2.0
        else:
            # upper-triangular: r < s guaranteed by build_qubo_matrix
            J[r, s]    = -v / 4.0
            J[s, r]    = -v / 4.0
            row_qsum[r] += v
            row_qsum[s] += v
            offset += v / 4.0

    h = -diag / 2.0 - row_qsum / 4.0
    return h, J, offset


# ──────────────────────────────────────────────────────────────────
# Analytical Ising from QUBO ingredients
# ──────────────────────────────────────────────────────────────────

def analytical_ising(
    U_c: np.ndarray,
    R: np.ndarray,
    alpha: float,
    beta: float,
    lam: float,
    k: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Compute Ising (h, J, C) analytically from QUBO building blocks.

    Closed-form expressions:
        J_{ij} = -(β·R_{ij} + 2λ) / 4
        h_i    = (α·U_i)/2 + λ(2k−n)/2 − (β/4)·Σⱼ≠ᵢ R_{ij}
        C      = Σᵢ [−α·Uᵢ + λ(1−2k)] / 2
                 + (n(n−1)/2)·λ/2
                 + (β/4)·Σᵢ<ⱼ R_{ij}

    Parameters
    ----------
    U_c : ndarray [n_rams]
        Utility vector for one class.
    R   : ndarray [n_rams, n_rams]
        Redundancy matrix (symmetric, zero diagonal).
    alpha, beta, lam : float
        QUBO hyperparameters.
    k : int
        Target active RAMs.

    Returns
    -------
    h, J, offset  (same contract as qubo_dict_to_ising)
    """
    n = len(U_c)

    # J: class-independent
    J = -(beta * R + 2.0 * lam) / 4.0
    np.fill_diagonal(J, 0.0)

    # h: class-specific
    # h_i = (α·U_i)/2 + λ(2k−n)/2 − (β/4)·Σⱼ≠ᵢ R_{ij}
    R_row_sum = R.sum(axis=1)  # Σⱼ R_{ij} (diagonal is 0)
    h = (alpha * U_c) / 2.0 + lam * (2 * k - n) / 2.0 - (beta / 4.0) * R_row_sum

    # Offset
    diag_sum   = (-alpha * U_c + lam * (1 - 2 * k)).sum() / 2.0
    offdiag_Q  = beta * R[np.triu_indices(n, k=1)].sum() + 2.0 * lam * (n * (n - 1) / 2)
    offset     = diag_sum + offdiag_Q / 4.0

    return h, J, float(offset)


# ──────────────────────────────────────────────────────────────────
# Ising graph statistics
# ──────────────────────────────────────────────────────────────────

def ising_statistics(
    h: np.ndarray,
    J: np.ndarray,
) -> dict:
    """
    Compute statistics of the Ising model.

    Parameters
    ----------
    h : ndarray [n_vars]
    J : ndarray [n_vars, n_vars]  (symmetric, zero diagonal)

    Returns
    -------
    dict with keys:
        n_vars, n_edges, max_edges, density,
        J_min, J_max, J_mean, J_std,
        h_min, h_max, h_mean, h_std,
        frustration_ratio,
        pct_afm, pct_fm,
        weighted_degree_mean, weighted_degree_std,
        effective_sparsity   (fraction of |J_ij| < 5% of |J_max|)
    """
    n  = len(h)
    Ji = J[np.triu_indices(n, k=1)]   # upper-triangular values

    n_edges   = int(np.count_nonzero(Ji))
    max_edges = n * (n - 1) // 2
    density   = n_edges / max_edges if max_edges > 0 else 0.0

    # Frustration: for a graph with coupling signs, a triangle (i,j,k) is
    # frustrated if J_ij * J_jk * J_ik < 0.
    # For uniformly AFM (all J<0): J_ij*J_jk*J_ik = (-)(-)(-)= - < 0  → frustrated.
    # So frustration_ratio = fraction of triangles (with all 3 edges present) that are frustrated.
    # For all-negative J on a complete graph: 100%.
    pct_afm   = float((Ji < 0).mean()) * 100.0
    pct_fm    = float((Ji > 0).mean()) * 100.0
    frust     = 100.0 if pct_afm == 100.0 else _frustration_sample(J, n, sample=min(2000, max_edges))

    # Weighted degree
    wdeg = np.abs(J).sum(axis=1)  # Σⱼ |J_{ij}| per node

    # Effective sparsity: fraction of |J_ij| < 5% of max |J|
    thresh = 0.05 * np.abs(Ji).max() if np.abs(Ji).max() > 0 else 1e-9
    eff_sparse = float((np.abs(Ji) < thresh).mean()) * 100.0

    return {
        "n_vars":                n,
        "n_edges":               n_edges,
        "max_edges":             max_edges,
        "density":               density,
        "J_min":                 float(Ji.min()),
        "J_max":                 float(Ji.max()),
        "J_mean":                float(Ji.mean()),
        "J_std":                 float(Ji.std()),
        "J_median":              float(np.median(Ji)),
        "h_min":                 float(h.min()),
        "h_max":                 float(h.max()),
        "h_mean":                float(h.mean()),
        "h_std":                 float(h.std()),
        "pct_afm":               pct_afm,
        "pct_fm":                pct_fm,
        "frustration_ratio":     frust,
        "wdeg_mean":             float(wdeg.mean()),
        "wdeg_std":              float(wdeg.std()),
        "effective_sparsity":    eff_sparse,
    }


def _frustration_sample(J: np.ndarray, n: int, sample: int = 2000) -> float:
    """Estimate frustration ratio by sampling random triangles."""
    rng  = np.random.default_rng(0)
    idx  = np.array(np.triu_indices(n, k=1)).T
    sel  = rng.choice(len(idx), size=min(sample, len(idx)), replace=False)
    # For each sampled edge (i,j), pick random k≠i,j and check triangle
    frust = 0
    total = 0
    for (i, j) in idx[sel]:
        k = int(rng.choice([x for x in range(n) if x != i and x != j]))
        if J[i, j] != 0 and J[j, k] != 0 and J[i, k] != 0:
            total += 1
            if J[i, j] * J[j, k] * J[i, k] < 0:
                frust += 1
    return 100.0 * frust / total if total > 0 else float("nan")


# ──────────────────────────────────────────────────────────────────
# Data loading (inline, mirrors experiments)
# ──────────────────────────────────────────────────────────────────

def _load_emnist(cfg: dict) -> tuple:
    from torchvision.datasets import EMNIST
    from torchvision import transforms
    from tqdm.auto import tqdm

    threshold  = cfg["dataset"]["threshold"]
    train_size = cfg["dataset"]["train_size"]
    val_split  = cfg["dataset"]["val_split"]
    data_dir   = _ROOT / "data" / "raw"

    transform = transforms.ToTensor()
    train_ds  = EMNIST(root=data_dir, split="digits", train=True,
                       download=True, transform=transform)

    def ds_to_numpy(ds, n):
        X, y = [], []
        for i in tqdm(range(min(n, len(ds))), desc="  Loading", leave=False):
            img, lbl = ds[i]
            X.append(img.numpy().reshape(-1).astype(np.float32))
            y.append(lbl)
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

    X_all, y_all = ds_to_numpy(train_ds, train_size)
    X_bin = (X_all > threshold).astype(np.uint8)

    X_train, X_val, y_train, y_val = train_test_split(
        X_bin, y_all, test_size=val_split, random_state=42, stratify=y_all,
    )
    return X_train, X_val, y_train, y_val


# ──────────────────────────────────────────────────────────────────
# Main: pipeline → Ising analysis → save npz
# ──────────────────────────────────────────────────────────────────

def run(args: argparse.Namespace) -> None:
    npz_path = _ISING_NPZ
    if not args.fresh and npz_path.exists():
        print(f"Ising analysis already exists: {npz_path.relative_to(_ROOT)}")
        print("Use --fresh to recompute.")
        _print_cached_stats(npz_path)
        return

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    qcfg = cfg["qubo"]
    wcfg = cfg["wisard"]
    alpha    = qcfg["alpha"]
    beta     = qcfg["beta"]
    lam      = qcfg["lam"]
    k_ratio  = args.k_ratio
    seed     = args.seed
    a_size   = wcfg["address_size"]

    print("=" * 60)
    print("  QUBO → Ising Conversion Analysis")
    print("=" * 60)
    print(f"  seed={seed}  k_ratio={k_ratio}  α={alpha}  β={beta}  λ={lam}")
    print(f"  address_size={a_size}")

    print("\nLoading EMNIST...")
    X_train, X_val, y_train, y_val = _load_emnist(cfg)
    print(f"  Train {X_train.shape}  Val {X_val.shape}")

    print("\nTraining WiSARD...")
    t0 = time.perf_counter()
    model = WiSARD(input_size=X_train.shape[1], address_size=a_size, seed=seed)
    model.fit(X_train, y_train, verbose=True)
    n_rams    = model.n_rams
    n_classes = len(model.classes_)
    k         = max(1, int(k_ratio * n_rams))
    print(f"  n_rams={n_rams}  k={k}  n_classes={n_classes}  ({time.perf_counter()-t0:.1f}s)")

    print("\nComputing activation tensor...")
    t0 = time.perf_counter()
    A = build_activation_tensor(model, X_val)
    print(f"  A{A.shape}  ({time.perf_counter()-t0:.1f}s)")

    print("Computing utility + redundancy...")
    t0 = time.perf_counter()
    U = compute_margin_utility(A, y_val, normalize=True)
    R = compute_redundancy_matrix(A, absolute=True)
    print(f"  U{U.shape}  R{R.shape}  ({time.perf_counter()-t0:.1f}s)")

    # Convert to Ising for all classes
    print("\nConverting QUBO → Ising for all classes...")
    h_all      = np.zeros((n_classes, n_rams), dtype=np.float64)
    J_ref      = None   # J is class-independent; store once
    offset_all = np.zeros(n_classes, dtype=np.float64)
    stats_all  = []

    for c in range(n_classes):
        Q_c     = build_qubo_matrix(U[c], R, alpha=alpha, beta=beta, lam=lam, k=k)
        h_c, J_c, off_c = qubo_dict_to_ising(Q_c, num_vars=n_rams)
        h_all[c]      = h_c
        offset_all[c] = off_c
        if J_ref is None:
            J_ref = J_c   # store once (class-independent)
        stats_all.append(ising_statistics(h_c, J_c))

    # Verify J is class-independent (should match analytical)
    h_an, J_an, _ = analytical_ising(U[0], R, alpha, beta, lam, k)
    max_J_diff = np.abs(J_ref - J_an).max()
    max_h_diff = np.abs(h_all[0] - h_an).max()
    print(f"  Analytical vs dict conversion: max|ΔJ|={max_J_diff:.2e}  max|Δh|={max_h_diff:.2e}")

    # J class-independence check
    if n_classes > 1:
        Q_c1    = build_qubo_matrix(U[1], R, alpha=alpha, beta=beta, lam=lam, k=k)
        _, J_c1, _ = qubo_dict_to_ising(Q_c1, num_vars=n_rams)
        diff    = np.abs(J_ref - J_c1).max()
        print(f"  J class-independence: max|J_class0 - J_class1| = {diff:.2e}  "
              f"({'CONFIRMED ✓' if diff < 1e-10 else 'WARNING: class-dependent'})")

    # Save
    _ISING_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        npz_path,
        h=h_all,
        J=J_ref,
        U=U,
        R=R,
        alpha=np.float64(alpha),
        beta=np.float64(beta),
        lam=np.float64(lam),
        k=np.int64(k),
        k_ratio=np.float64(k_ratio),
        n_rams=np.int64(n_rams),
        n_classes=np.int64(n_classes),
        offset=offset_all,
        seed=np.int64(seed),
        address_size=np.int64(a_size),
    )
    print(f"\n  Saved: {npz_path.relative_to(_ROOT)}")

    # Print summary statistics
    _print_stats(h_all, J_ref, stats_all, n_classes, n_rams, k, alpha, beta, lam)


def _print_stats(h_all, J, stats_all, n_classes, n_rams, k, alpha, beta, lam):
    s = stats_all[0]   # J stats same for all classes
    print()
    print("=" * 60)
    print("  ISING MODEL STATISTICS")
    print("=" * 60)
    print(f"  Variables      : {s['n_vars']} (one per RAM)")
    print(f"  Edges          : {s['n_edges']} of {s['max_edges']} (K_{s['n_vars']})")
    print(f"  Graph density  : {s['density']:.4f}")
    print(f"  J range        : [{s['J_min']:.4f}, {s['J_max']:.4f}]")
    print(f"  J mean±std     : {s['J_mean']:.4f} ± {s['J_std']:.4f}")
    print(f"  J median       : {s['J_median']:.4f}  "
          f"(cardinality-only: {-lam/2:.4f})")
    print(f"  %% antiferromagn.: {s['pct_afm']:.1f}%%")
    print(f"  Frustration    : {s['frustration_ratio']:.1f}%%")
    print(f"  Eff. sparsity  : {s['effective_sparsity']:.1f}%% "
          f"(|J|<5%% of max)")
    print(f"  J (cardinality): {-lam/2:.4f}  (dominant contribution)")
    print(f"  J (redundancy) : up to {-beta/4:.4f} additional per unit R")
    print()
    print(f"  h (all classes, all RAMs):")
    print(f"    range  : [{h_all.min():.4f}, {h_all.max():.4f}]")
    print(f"    mean±std: {h_all.mean():.4f} ± {h_all.std():.4f}")
    print(f"    bias term: λ(2k−n)/2 = {lam*(2*k-n_rams)/2:.4f}")
    print(f"    utility range: [0, α/2] = [0, {alpha/2:.4f}]")
    print("=" * 60)


def _print_cached_stats(path: Path) -> None:
    data = np.load(path)
    h, J = data["h"], data["J"]
    n = int(data["n_rams"])
    Ji = J[np.triu_indices(n, k=1)]
    print(f"  Cached: n_vars={n}  J_mean={Ji.mean():.4f}  "
          f"h_range=[{h.min():.3f},{h.max():.3f}]  "
          f"seed={int(data['seed'])}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="QUBO → Ising conversion and analysis for QUBO-WiSARD"
    )
    p.add_argument("--config",  type=Path, default=_ROOT / "configs" / "default.yaml")
    p.add_argument("--seed",    type=int,  default=1,
                   help="WiSARD training seed (default: 1)")
    p.add_argument("--k-ratio", dest="k_ratio", type=float, default=0.8,
                   help="Target compression ratio κ (default: 0.8)")
    p.add_argument("--fresh",   action="store_true",
                   help="Recompute even if cached .npz exists.")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
