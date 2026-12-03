"""The decisive QUBO-vs-greedy-top-k test, run where it can actually discriminate.

The first top-k comparison used the Gaussian encoding at n=5. That is the wrong place
to look: the n=30 ablation showed Gaussian is the low-headroom regime (Full - Random is
about 0.03 on Letter), so every selection method is squeezed into a narrow band and the
test has little power. Under the uniform encoding the headroom on Letter is 0.0837,
roughly ten times larger, and the QUBO's advantage over random selection is +0.0870.

If the pairwise redundancy term ever earns its place over an O(R log R) sort by utility,
it will show up there. This runs uniform at 30 seeds so the comparison is significant.

NOTE: results are checkpointed per dataset. An earlier run of this script lost roughly
fifteen minutes of completed work to a machine restart because nothing was written until
the very end; each dataset now saves as soon as it finishes, and a rerun skips whatever
is already on disk.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import run_cost_metrics as m  # noqa: E402

m.ENCODING = "uniform"
SEEDS = tuple(range(1, 31))


def _partial_path(dataset):
    return _HERE / f"topk_uniform_partial_{dataset}.csv"


def collect(datasets=None):
    """Run each dataset, reusing any checkpoint already on disk."""
    datasets = datasets or m.DATASETS
    frames = []
    for ds in datasets:
        path = _partial_path(ds)
        if path.exists():
            print(f"=== {ds}: reaproveitando checkpoint ===", flush=True)
            frames.append(pd.read_csv(path))
            continue
        print(f"=== {ds} (uniform, {len(SEEDS)} seeds) ===", flush=True)
        frame = pd.DataFrame(m.run_dataset(ds, seeds=SEEDS))
        frame.to_csv(path, index=False)
        print(f"    checkpoint gravado: {path.name}", flush=True)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def report(df):
    from scipy.stats import wilcoxon

    df = df.copy()
    df["mem_frac_qubo"] = df.entries_qubo / df.total_entries
    df["speedup_qubo"] = df.t_full_s / df.t_qubo_s
    df["headroom"] = df.acc_full - df.acc_random
    df["gain"] = df.acc_qubo - df.acc_random
    df["gain_vs_topk"] = df.acc_qubo - df.acc_topk

    print("\n" + "=" * 78)
    print("QUBO vs GREEDY TOP-K  (uniform encoding, 30 seeds, paired Wilcoxon)")
    print("=" * 78)
    print(f"\n{'dataset':<18}{'k':>5}{'QUBO':>9}{'top-k':>9}{'delta':>10}{'W/L':>8}{'p':>10}")
    print("-" * 70)
    rows = []
    for (ds, k), sub in df.groupby(["dataset", "kappa"]):
        q = sub.sort_values("seed").acc_qubo.values
        t = sub.sort_values("seed").acc_topk.values
        d = q - t
        p = wilcoxon(q, t).pvalue if np.any(d) else 1.0
        s = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
        print(f"{ds:<18}{k:>5}{q.mean():>9.4f}{t.mean():>9.4f}{d.mean():>+10.4f}"
              f"{int((d > 0).sum()):>5}/{len(d)}{p:>9.4f}{s}")
        rows.append(dict(dataset=ds, kappa=k, qubo=q.mean(), topk=t.mean(),
                         delta=d.mean(), wins=int((d > 0).sum()), n=len(d), p=p))

    out = pd.DataFrame(rows)
    print(f"\nmean QUBO - top-k : {df.gain_vs_topk.mean():+.4f}")
    print(f"mean QUBO - random: {df.gain.mean():+.4f}")
    print(f"cells where QUBO beats top-k significantly: "
          f"{int(((out.p < 0.05) & (out.delta > 0)).sum())}/{len(out)}")
    print(f"cells where top-k beats QUBO significantly: "
          f"{int(((out.p < 0.05) & (out.delta < 0)).sum())}/{len(out)}")
    return df, out


if __name__ == "__main__":
    df = collect()
    df.to_csv(_HERE / "topk_uniform_detailed.csv", index=False)
    full, summary = report(df)
    summary.to_csv(_HERE / "topk_uniform_summary.csv", index=False)
    print(f"\ngravado: topk_uniform_summary.csv ({len(summary)} celulas)")
