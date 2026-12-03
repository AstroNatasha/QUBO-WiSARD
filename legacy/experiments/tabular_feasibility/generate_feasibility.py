"""
Tabular WiSARD feasibility study — structural (dry-run) analysis.

NO experiments are run and NO datasets are loaded. This script computes the
*structural* QUBO-WiSARD quantities that follow purely from dataset geometry
(features, classes) and the WiSARD parameterization (thermometer resolution T,
address_size a), for the candidate tabular datasets requested by Leandro
Santiago / Priscila.

Structural relations (identical to the image pipeline, see
src/qubo_wizard/wisard.py and src/qubo_wizard/qubo.py):

    d_eff  = n_features * T                       # bits after thermometer encoding
    R      = floor(d_eff / address_size)          # RAMs per class  (n_rams)
    R_tot  = R * n_classes                         # total RAMs across all classes
    vars   = R                                     # QUBO binary vars per class (1/RAM)
    coupl  = R * (R - 1) / 2                        # fully-connected off-diagonal terms

The redundancy term in build_qubo_matrix() connects every RAM pair (r<s), so the
per-class QUBO is a complete graph on R nodes: R(R-1)/2 couplers.

Feasibility rule of thumb (on R = RAMs per class):
    R < 5           : degenerate / not useful
    5  <= R < 15    : weak but possible
    15 <= R <= 100  : useful range
    100 < R <= 150  : useful (upper end)
    R > 150         : potentially expensive; flag for review

Dataset dimensions are the canonical UCI/Statlog nominal values (the raw data is
not versioned in this repo — see .gitignore). They are FIXED reference specs, not
values loaded from disk; anyone re-running on the actual downloads should sanity
check the sample counts.

Outputs (written next to this file):
    feasibility_table.csv
    feasibility_table.tex
"""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).parent

# ----------------------------------------------------------------------------
# Candidate datasets — canonical UCI / Statlog specifications.
# (name, n_samples, n_features, n_classes, note)
# ----------------------------------------------------------------------------
DATASETS = [
    ("Letter Recognition", 20000, 16, 26, "UCI Letter Recognition"),
    ("PenDigits",          10992, 16, 10, "UCI Pen-Based Recognition of Handwritten Digits"),
    ("Satimage",            6435, 36,  6, "Statlog (Landsat Satellite)"),
    ("Image Segmentation",  2310, 19,  7, "Statlog (Image Segmentation)"),
    ("Vehicle",              846, 18,  4, "Statlog (Vehicle Silhouettes)"),
    ("OptDigits",           5620, 64, 10, "UCI Optical Digits, tabular 8x8 = 64 features"),
]

# Candidate WiSARD configurations for tabular data (Leandro Santiago's guidance).
T_VALUES = [10, 15, 20]
ADDRESS_SIZES = [10, 15, 20]

# The image protocol config — kept ONLY to demonstrate collapse on tabular data.
IMAGE_T = 3
IMAGE_A = 28


def classify(R: int) -> tuple[str, bool, bool, bool]:
    """Return (category, degenerate, feasible, flag_expensive) for a given R."""
    if R < 5:
        return "degenerate", True, False, False
    if R < 15:
        return "weak", False, True, False
    if R <= 100:
        return "useful", False, True, False
    if R <= 150:
        return "useful-upper", False, True, False
    return "expensive-flag", False, True, True


def metrics(n_features: int, n_classes: int, T: int, a: int) -> dict:
    d_eff = n_features * T
    R = d_eff // a                       # floor — leftover bits discarded (wisard.py)
    R_tot = R * n_classes
    vars_pc = R
    coupl_pc = R * (R - 1) // 2
    category, degenerate, feasible, flag = classify(R)
    return dict(
        d_eff=d_eff, R=R, R_tot=R_tot, vars_pc=vars_pc, coupl_pc=coupl_pc,
        category=category, degenerate=degenerate, feasible=feasible, flag_expensive=flag,
    )


def recommend(rows_for_ds: list[dict]) -> tuple[str, str]:
    """
    Pick the recommended (T, a) for one dataset and a short justification.

    Preference order:
      1. configs whose R is in the useful range [15, 100];
      2. among those, higher thermometer resolution T (better for tabular);
      3. tie-break toward address_size = 20 (Leandro's suggested tuple size);
      4. tie-break toward the R closest to the middle of the useful band (~50).
    If no config is useful, fall back to the feasible config with the largest R
    (push away from degeneracy); if none is feasible, flag the dataset.
    """
    useful = [r for r in rows_for_ds if 15 <= r["R"] <= 100]
    pool = useful if useful else [r for r in rows_for_ds if r["feasible"]]
    if not pool:
        # nothing feasible — recommend the config with the largest R anyway
        best = max(rows_for_ds, key=lambda r: r["R"])
        return (f"T={best['T']}, a={best['address_size']}",
                f"all candidate configs degenerate (max R={best['R']}); "
                f"increase T or lower address_size before benchmarking")

    def score(r):
        return (r["T"], 1 if r["address_size"] == 20 else 0, -abs(r["R"] - 50))

    best = max(pool, key=score)
    band = "useful range" if useful else "feasible (weak) range"
    return (f"T={best['T']}, a={best['address_size']}",
            f"R={best['R']} in {band}; resolution T={best['T']}, "
            f"tuple size a={best['address_size']}")


def build_rows() -> list[dict]:
    rows: list[dict] = []
    for name, n_samp, n_feat, n_cls, note in DATASETS:
        ds_rows = []
        for T in T_VALUES:
            for a in ADDRESS_SIZES:
                m = metrics(n_feat, n_cls, T, a)
                ds_rows.append(dict(
                    dataset=name, n_samples=n_samp, n_features=n_feat,
                    n_classes=n_cls, T=T, address_size=a, note=note, **m,
                ))
        rec_cfg, rec_why = recommend(ds_rows)
        for r in ds_rows:
            r["recommended_for_dataset"] = rec_cfg
            r["recommendation_reason"] = rec_why
        rows.extend(ds_rows)
    return rows


CSV_FIELDS = [
    "dataset", "n_samples", "n_features", "n_classes", "T", "address_size",
    "d_eff", "R", "R_tot", "vars_pc", "coupl_pc",
    "degenerate", "feasible", "flag_expensive", "category",
    "recommended_for_dataset",
]

CSV_HEADER_ALIASES = {
    "n_samples": "raw_samples",
    "n_features": "raw_features",
    "n_classes": "n_classes",
    "T": "thermometer_T",
    "d_eff": "effective_binary_dim",
    "R": "rams_per_class",
    "R_tot": "total_rams",
    "vars_pc": "qubo_vars_per_class",
    "coupl_pc": "qubo_couplers_per_class",
    "flag_expensive": "flag_for_review",
    "recommended_for_dataset": "recommended_config",
}


def write_csv(rows: list[dict]) -> Path:
    out = HERE / "feasibility_table.csv"
    header = [CSV_HEADER_ALIASES.get(f, f) for f in CSV_FIELDS]
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([r[f] for f in CSV_FIELDS])
    return out


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("&", r"\&")


def write_tex(rows: list[dict]) -> Path:
    out = HERE / "feasibility_table.tex"
    lines = [
        r"% Auto-generated by experiments/tabular_feasibility/generate_feasibility.py",
        r"% Tabular WiSARD feasibility — structural (dry-run) analysis.",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Structural feasibility of candidate tabular WiSARD configurations. "
        r"$d_{\mathrm{eff}}=n_{\mathrm{feat}}\cdot T$; $R=\lfloor d_{\mathrm{eff}}/a\rfloor$ "
        r"RAMs per class; couplers per class $=R(R-1)/2$. Feasibility rule on $R$: "
        r"$<5$ degenerate, $5$--$15$ weak, $15$--$100$ useful, $>150$ flag for review.}",
        r"\label{tab:tabular-feasibility}",
        r"\begin{tabular}{llrrrrrrrl}",
        r"\toprule",
        r"Dataset & $C$ & $T$ & $a$ & $d_{\mathrm{eff}}$ & $R$ & $R_{\mathrm{tot}}$ & "
        r"vars/c & coupl/c & Verdict \\",
        r"\midrule",
    ]
    prev = None
    for r in rows:
        if prev is not None and r["dataset"] != prev:
            lines.append(r"\midrule")
        prev = r["dataset"]
        ds = _tex_escape(r["dataset"]) if r["T"] == T_VALUES[0] and r["address_size"] == ADDRESS_SIZES[0] else ""
        verdict = {
            "degenerate": "degenerate", "weak": "weak", "useful": "useful",
            "useful-upper": "useful", "expensive-flag": "flag: expensive",
        }[r["category"]]
        lines.append(
            f"{ds} & {r['n_classes']} & {r['T']} & {r['address_size']} & "
            f"{r['d_eff']} & {r['R']} & {r['R_tot']} & {r['vars_pc']} & "
            f"{r['coupl_pc']} & {verdict} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out.write_text("\n".join(lines))
    return out


def image_config_collapse() -> list[dict]:
    """Demonstrate the T=3, a=28 image config collapsing on tabular data."""
    out = []
    for name, n_samp, n_feat, n_cls, note in DATASETS:
        m = metrics(n_feat, n_cls, IMAGE_T, IMAGE_A)
        out.append(dict(dataset=name, n_features=n_feat, n_classes=n_cls, **m))
    return out


def main() -> None:
    rows = build_rows()
    csv_path = write_csv(rows)
    tex_path = write_tex(rows)

    print(f"wrote {csv_path}  ({len(rows)} rows)")
    print(f"wrote {tex_path}")
    print()
    print("=== Image config T=3, a=28 forced on tabular data (collapse demo) ===")
    print(f"{'dataset':22s} {'feat':>4s} {'d_eff':>6s} {'R':>4s}  verdict")
    for r in image_config_collapse():
        print(f"{r['dataset']:22s} {r['n_features']:>4d} {r['d_eff']:>6d} "
              f"{r['R']:>4d}  {r['category']}")
    print()
    print("=== Recommended first config per dataset ===")
    seen = set()
    for r in rows:
        if r["dataset"] in seen:
            continue
        seen.add(r["dataset"])
        print(f"{r['dataset']:22s} -> {r['recommended_for_dataset']:14s} "
              f"| {r['recommendation_reason']}")


if __name__ == "__main__":
    main()
