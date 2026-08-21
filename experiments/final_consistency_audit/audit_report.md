# QUBO-WiSARD — Final Consistency Audit

*Read-only audit of all completed experiments. 29/29 checks pass (1 informational note). No experiments run; nothing modified.*

## Category verdicts

| Category | Verdict | Checks |
|---|:--:|--:|
| 1. IMAGE labelling | **PASS** | 5/5 |
| 2. TABULAR labelling | **PASS** | 7/7 |
| 3. Per-row numeric consistency | **PASS** | 5/5 |
| 4. Encoding ablation integrity | **PASS** | 5/5 |
| 5. Statistical claims | **PASS** | 3/3 |
| 6. Cost claims | **PASS** | 4/4 |

**Overall: PASS** (29/29 checks pass, 1 note(s)).

## Informational notes (not failures)

- **[6. Cost claims]** consolidated_summary_table.csv image opt-time lacks inline 'estimated' marker (value correct: 110.7/3=36.9); disclosed in .tex caption + final_protocol_table — minor doc nit in consolidated_summary_table.csv

## Inconsistencies found

**None.** Every recomputed quantity matched its stored value; labelling, reproduction, encoding integrity, statistical and cost claims all verified.

## Detailed checks

| Category | Check | Status | Detail |
|---|---|:--:|---|
| 1. IMAGE labelling | image datasets == {EMNIST, MNIST} | PASS | ['EMNIST', 'MNIST'] |
| 1. IMAGE labelling | image T == 3 | PASS | [3] |
| 1. IMAGE labelling | image address_size == 28 | PASS | [28] |
| 1. IMAGE labelling | image encoding labelled Uniform | PASS | ['Uniform'] |
| 1. IMAGE labelling | image described as 'binary' | PASS |  |
| 2. TABULAR labelling | tabular datasets == {PenDigits, LetterRecognition, Satimage} | PASS | ['LetterRecognition', 'PenDigits', 'Satimage'] |
| 2. TABULAR labelling | tabular T == 20 | PASS | [20] |
| 2. TABULAR labelling | tabular address_size == 20 | PASS | [20] |
| 2. TABULAR labelling | tabular recommended encoding == Gaussian | PASS | ['Gaussian'] |
| 2. TABULAR labelling | ablation encodings == {uniform, quantile, gaussian} | PASS | ['gaussian', 'quantile', 'uniform'] |
| 2. TABULAR labelling | ablation T/address_size == 20/20 | PASS |  |
| 2. TABULAR labelling | final table has explicit domain labels (no unlabelled mix) | PASS |  |
| 3. Per-row numeric consistency | tabular_T15_a20: vars/couplers/gain/loss/reduction (9 rows) | PASS | 9 rows OK |
| 3. Per-row numeric consistency | tabular_T20_a20: vars/couplers/gain/loss/reduction (9 rows) | PASS | 9 rows OK |
| 3. Per-row numeric consistency | encoding_ablation: vars/couplers/gain/loss/reduction (27 rows) | PASS | 27 rows OK |
| 3. Per-row numeric consistency | detailed random rows: kept==floor(κR) & reduction exact (90 rows) | PASS | 90 rows OK |
| 3. Per-row numeric consistency | final_protocol_table: vars/couplers/gain/loss (15 rows) | PASS | 15 rows OK |
| 4. Encoding ablation integrity | uniform reproduces tabular_T20_a20 exactly (max|Δ|) | PASS | max|Δ|=0.00e+00 |
| 4. Encoding ablation integrity | encode() always fit on X_tr (train) for train/val/test | PASS | first-arg of 3 calls: ['X_tr'] |
| 4. Encoding ablation integrity | thresholds fit on train only; val/test transformed with train params | PASS | functional check on all 3 encodings |
| 4. Encoding ablation integrity | identical d_eff/R/couplers across encodings per dataset | PASS | all datasets OK |
| 4. Encoding ablation integrity | gaussian near-zero-variance guard present | PASS |  |
| 5. Statistical claims | QUBO vs Random paired tests use matched 5 seeds (45 cells) | PASS | all cells matched, n=5 |
| 5. Statistical claims | n=5 caveat (min two-sided p=0.0625) stated in stats reports | PASS | all present |
| 5. Statistical claims | no false two-sided p<0.05 significance claim | PASS | none |
| 6. Cost claims | image optimization time marked ESTIMATED | PASS | dagger+note present |
| 6. Cost claims | consolidated summary table (.tex) flags image opt-time estimate | PASS | caption + per-cell dagger present |
| 6. Cost claims | consolidated_summary_table.csv image opt-time lacks inline 'estimated' marker (value correct: 110.7/3=36.9); disclosed in .tex caption + final_protocol_table | NOTE | minor doc nit in consolidated_summary_table.csv |
| 6. Cost claims | tabular opt times read from detailed CSVs (present, >0) | PASS |  |
| 6. Cost claims | QUBO solving identified as the bottleneck | PASS |  |

## Verified facts (highlights)

- **vars/class == R** and **couplers/class == R(R−1)/2** on every row of every summary and the final table.
- **gain == QUBO−Random**, **loss == Full−QUBO**, **reduction == 100·(1−kept/R)** recomputed and matched (tol 5e-4).
- **uniform encoding reproduces tabular_T20_a20 exactly** (max|Δ| = 0).
- **Encodings fit thresholds on train only**; val/test transformed with train parameters (code + functional check); identical d_eff/R/couplers across encodings per dataset.
- **Paired QUBO-vs-Random tests use matched 5 seeds**; the n=5 caveat (min two-sided p=0.0625) is stated; no false two-sided p<0.05 claim.
- **Image opt times marked estimated**; tabular opt times come from detailed CSVs; **QUBO solving is identified as the bottleneck**.

## Is the final protocol table safe to use?

**Yes.** `final_protocol_decision/final_protocol_table.*` is internally consistent, correctly labelled (IMAGE vs TABULAR, no unlabelled mixing), and every derived column recomputes correctly. It is safe for a paper or collaborator update, with the standing caveats already noted in the report: (i) image per-κ optimization times are **estimates** (per-seed total ÷ 3, flagged with †); (ii) image and tabular numbers come from different runs (both binary/SA) so cross-domain accuracy is protocol-level, not head-to-head; (iii) n=5 → report effect sizes and consistency, not two-sided significance.

*Generated 2026-07-10. Read-only audit.*