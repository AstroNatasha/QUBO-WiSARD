"""Run only the two ablation cells lost when the previous session was torn down.

uniform x3, quantile x3 and gaussian/PenDigits already completed with 30 seeds and
are on disk; this fills in gaussian/LetterRecognition and gaussian/Satimage, then
rebuilds the global summary from all nine cells.
"""
import time
from pathlib import Path

import run_ablation as RA

MISSING = [("gaussian", "LetterRecognition"), ("gaussian", "Satimage")]

OUT = RA.OUT
rep = RA.Reporter(len(MISSING) * len(RA.SEEDS) * (1 + len(RA.K_RATIOS)),
                  OUT / "benchmark_resume.log", OUT / "progress.json",
                  title="encoding-ablation-resume")
rep.log(f"RESUME: filling {MISSING}")

raw_by_ds, dims_by_ds = {}, {}
for enc, name in MISSING:
    if name not in raw_by_ds:
        oml, ver = RA.DATASETS[name]
        raw_by_ds[name], dims_by_ds[name] = RA.load_raw_splits(oml, ver)

t0 = time.perf_counter()
for enc, name in MISSING:
    c0 = time.perf_counter()
    rows, dims, R, coup = RA.run_cell(name, enc, raw_by_ds[name], dims_by_ds[name], rep)
    summ = RA.summarize_cell(rows, dims, R, coup, enc, name)
    RA.write_cell_outputs(rows, summ, dims, R, coup, enc, name,
                          time.perf_counter() - c0)
    rep.log(f"  wrote {enc}/{name}")

# Rebuild the global summary across all nine cells from what is on disk.
import pandas as pd
frames = []
for enc in RA.ENCODINGS:
    for name in RA.DATASETS:
        f = OUT / enc / name / "results_summary.csv"
        if f.exists():
            frames.append(pd.read_csv(f))
all_summ = pd.concat(frames, ignore_index=True)
all_summ.to_csv(OUT / "encoding_ablation_summary.csv", index=False)
rep.log(f"global summary rebuilt from {len(frames)} cells "
        f"({time.perf_counter() - t0:.0f}s)")
print(f"DONE: {len(frames)} cells in encoding_ablation_summary.csv")
