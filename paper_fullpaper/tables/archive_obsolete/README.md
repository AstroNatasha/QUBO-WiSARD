# Obsolete tables — archived, do not use as-is

These LaTeX tables are **archived, not deleted**. They are kept only for provenance and
must **not** be `\input` into the manuscript in their current state.

## Files

- `dataset_plan_OBSOLETE_TBD_UNRUN_DATASETS.tex`
  (originally `tables/dataset_plan.tex`, label `tab:dataset_plan`)
- `main_benchmark_OBSOLETE_TBD.tex`
  (originally `tables/main_benchmark.tex`, label `tab:main_benchmark`)

## Why they were archived

- They were part of an **earlier full-paper blueprint**, created before the experiments
  were completed.
- They contain **`TBD` placeholder values** and, in the case of `dataset_plan`, **datasets
  that were never run** (Iris, Wine, Breast Cancer Wisconsin, Optical Digits, Segment,
  Vehicle, Shuttle). `main_benchmark` additionally assumes a single `T=3`, `a=28`
  configuration for all datasets, which is superseded by the two-protocol methodology.
- They are now **superseded** by:
  - **Appendix A (Dataset Details)** — `appendices/a_dataset_details.tex`, with real
    dimensions and splits for the five completed datasets only; and
  - the **real result tables** already inserted or referenced in Sections 05 and 06 and
    Appendix B (`final_protocol_table`, `final_recommended_results`,
    `encoding_ablation_summary`, `encoding_study`, `t15_vs_t20_comparison`,
    `tabular_summary`).

At the time of archiving these files were **unreferenced** by any manuscript section
(no `\input` and no `\ref` to `tab:dataset_plan` or `tab:main_benchmark`).

## If you need them

Do not use them unless they are **regenerated from completed experiments** (i.e. the
`TBD` values filled and the unrun datasets removed or actually run). For the current paper,
use Appendix A and the real result tables instead.
