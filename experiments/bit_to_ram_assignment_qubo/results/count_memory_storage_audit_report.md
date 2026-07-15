# What does count-aware memory cost? — Storage audit (Step 15)

## Motivation (Step 14)

The **Step-14 protocol memo** (`protocol_decision_memo.md`) recommended keeping both protocols — `binary_argmax` as the simplified, reversible-friendly model and **`count_log` as the primary practical measurement basis** — on *validity* grounds: the binary rule does not merely score lower (Step 13: −0.152 vs `count_log`), it **distorts mapping comparison** by rewarding tie-gaming. The memo flagged exactly one unmeasured input to that decision: **count memory may cost more storage**, which matters for the paper's compression framing. Step 13 explicitly did not evaluate it. This step does.

**This is an audit, not a new large experiment.** Storage is a *train-time* property, so **no test evaluation is performed at all**; 20 random mappings per split suffice for storage statistics; and the surviving CandidateB effect is **read from Step 13's existing outputs** rather than recomputed (Step 14 established that recomputing would reproduce identical numbers).

**Scope.** This measures **classical** memory/storage implications. It does **not** validate the SA-QUBO solver or a quantum implementation. No final-protocol, quantum-advantage, hardware-feasibility or general-superiority claim.

## Setup

- datasets: **LetterRecognition, PenDigits, USPS, OptDigits, Satimage, Spambase, WineQualityWhite**
- the 11 Step-13 cells x 5 seeds [0, 1, 2, 3, 4] = 55 audited splits; **20 random mappings** per split + 1 CandidateB-LS
- count memory built on **train only**; **no test data is touched anywhere in this step**
- all mappings feasible: **True**

### The storage arithmetic (stated up front, because it drives everything)

```
dense binary    = n_classes * R * 2^a * 1 bit          <- 1 bit per slot
dense fitted    = n_classes * R * 2^a * ceil(log2(max_count+1)) bits
sparse grouped  = nnz * (a + counter_bits)             <- must carry an a-bit address
sparse explicit = nnz * (a + log2(C) + log2(R) + counter_bits)
```

A dense binary slot costs **1 bit**; a sparse entry must carry its **`a`-bit address index**. So **sparse only beats dense binary when occupancy < 1/a** (< 0.10 for a=10, < 0.20 for a=5). This is measured below, not assumed. The grouped estimate omits C*R small per-group length headers — negligible, and deliberately not modelled.

## A/B/C. Dense size, observed occupancy, counter magnitude

| health | dataset | setting | C | R | 2^a | dense slots | occupancy | max count | counter bits | fit 4bit | fit 8bit |
|:--|---|:--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| degenerate-under-binary | Spambase | T5_a10 | 2 | 8 | 1024 | 16,384 | **0.013** | 1984 | 11.0 | 0.702 | 0.921 |
| degenerate-under-binary | Spambase | T5_a5 | 2 | 16 | 32 | 1,024 | **0.189** | 2066 | 12.0 | 0.554 | 0.824 |
| failing-under-binary | Satimage | T5_a10 | 6 | 18 | 1024 | 110,592 | **0.023** | 906 | 10.0 | 0.722 | 0.969 |
| failing-under-binary | Satimage | T5_a5 | 6 | 36 | 32 | 6,912 | **0.242** | 1121 | 11.0 | 0.511 | 0.866 |
| healthy | LetterRecognition | T10_a10 | 26 | 16 | 1024 | 425,984 | **0.026** | 604 | 10.0 | 0.797 | 0.980 |
| healthy | LetterRecognition | T5_a10 | 26 | 8 | 1024 | 212,992 | **0.029** | 600 | 10.0 | 0.814 | 0.983 |
| healthy | OptDigits | T5_a10 | 10 | 8 | 1024 | 81,920 | **0.079** | 290 | 8.6 | 0.931 | 1.000 |
| healthy | PenDigits | T10_a10 | 10 | 16 | 1024 | 163,840 | **0.039** | 757 | 10.0 | 0.766 | 0.988 |
| healthy | PenDigits | T5_a5 | 10 | 16 | 32 | 5,120 | **0.355** | 827 | 10.0 | 0.501 | 0.916 |
| healthy | USPS | T5_a10 | 10 | 8 | 1024 | 81,920 | **0.077** | 737 | 10.0 | 0.900 | 0.996 |
| weak-model-sanity | WineQualityWhite | T5_a5 | 5 | 11 | 32 | 1,760 | **0.280** | 1645 | 11.0 | 0.606 | 0.915 |

## D. Storage comparison (CandidateB-LS mapping, KB per model)

| dataset | setting | dense binary | dense fitted counts | sparse binary (grouped) | sparse count (grouped) | sparse count (explicit) | cheapest | count/binary |
|---|:--:|--:|--:|--:|--:|--:|:--|--:|
| Spambase | T5_a10 | **2.00** | 22.00 | 0.27 | 0.56 | 0.67 | `sparse_binary_grouped` | **2.10x** |
| Spambase | T5_a5 | **0.12** | 1.50 | 0.12 | 0.40 | 0.52 | `sparse_binary_grouped` | **3.41x** |
| Satimage | T5_a10 | **13.50** | 135.00 | 3.10 | 6.20 | 8.68 | `sparse_binary_grouped` | **2.00x** |
| Satimage | T5_a5 | **0.84** | 9.28 | 1.02 | 3.27 | 5.11 | `dense_binary` | **3.87x** |
| LetterRecognition | T10_a10 | **52.00** | 520.00 | 13.58 | 27.16 | 39.38 | `sparse_binary_grouped` | **2.00x** |
| LetterRecognition | T5_a10 | **26.00** | 260.00 | 7.61 | 15.22 | 21.31 | `sparse_binary_grouped` | **2.00x** |
| OptDigits | T5_a10 | **10.00** | 86.00 | 7.88 | 14.65 | 20.17 | `sparse_binary_grouped` | **1.86x** |
| PenDigits | T10_a10 | **20.00** | 200.00 | 7.88 | 15.77 | 22.07 | `sparse_binary_grouped` | **2.00x** |
| PenDigits | T5_a5 | **0.62** | 6.25 | 1.11 | 3.33 | 5.11 | `dense_binary` | **5.33x** |
| USPS | T5_a10 | **10.00** | 100.00 | 7.74 | 15.48 | 20.91 | `sparse_binary_grouped` | **2.00x** |
| WineQualityWhite | T5_a5 | **0.21** | 2.36 | 0.30 | 0.96 | 1.39 | `dense_binary` | **4.48x** |

`count/binary` = cheapest count-capable scheme / cheapest binary-capable scheme.

### Verdict on the storage objection

**The honest like-for-like answer: count memory costs 1.86x-5.33x binary (mean **2.82x**), comparing each scheme at its own best layout** — not the 8x-16x a naive dense `uint8`/`uint16` reading suggests. But the naive reading is wrong in *both* directions, and both corrections matter:

1. **Counters are NOT small — this cuts against count memory.** Max counts run 290-2066, needing **9-12 bits** (mean 10.3). A naive `uint8` layout would **silently truncate** in **10/11** cells. Anyone adopting count memory must use ~16-bit counters or an explicit fitted width; assuming `uint8` would be a bug, not a saving. (The heavy addresses are the near-constant-bit patterns — e.g. Spambase's all-zero address absorbs ~2000 samples.)

2. **Sparsity rescues counts — this cuts for count memory.** Mean occupancy is **0.123**, and sparse beats dense binary in **8/11** cells. The mechanism is the `a`-bit address index: at **a=10** the index dominates a ~10-bit counter, so adding counts merely doubles a sparse entry (1.99x on average across the 7 a=10 cells). At **a=5** the 5-bit index cannot amortise a ~10-bit counter, so counts cost 4.27x there. **Address width, not the count values, is what decides the overhead.**

3. **Against the *current* implementation the objection largely dissolves.** `MinimalWiSARD` stores a *dense* boolean table, and in **5/11** cells a **sparse count** memory is *smaller than the dense binary table already in use* (e.g. Spambase T5_a10: 0.6 KB vs 2.0 KB, Satimage T5_a10: 6.2 KB vs 13.5 KB, LetterRecognition T10_a10: 27.2 KB vs 52.0 KB). Switching to counts *and* a sparse layout would cost less storage than the status quo — though that is a comparison against an unoptimised baseline, so the like-for-like figure above is the one to quote.

**Bottom line for the Step-14 decision:** the storage objection to `count_log` is real but **modest and bounded (~2.8x, ~2x at a=10)**, and it is smallest exactly in the wide-address settings where count-aware inference helps most. It does not, on this evidence, override the *validity* argument that motivated Option 3 — but it is a genuine cost that belongs in any compression claim, and it is **not** the free lunch a 'sparsity fixes it' story would imply.

## E. Does CandidateB change the memory profile?

| dataset | setting | occupancy LS | occupancy random | delta | max count LS/rand | sparse-count bits LS/rand |
|---|:--:|--:|--:|--:|--:|--:|
| Spambase | T5_a10 | 0.0134 | 0.0124 | +0.0010 | 1984 / 1966 | 1.079x |
| Spambase | T5_a5 | 0.1891 | 0.1801 | +0.0090 | 2066 / 2055 | 1.065x |
| Satimage | T5_a10 | 0.0230 | 0.0242 | -0.0013 | 906 / 999 | 0.929x |
| Satimage | T5_a5 | 0.2422 | 0.2508 | -0.0086 | 1121 / 1126 | 0.966x |
| LetterRecognition | T10_a10 | 0.0261 | 0.0183 | +0.0078 | 604 / 523 | 1.455x |
| LetterRecognition | T5_a10 | 0.0293 | 0.0208 | +0.0085 | 600 / 483 | 1.469x |
| OptDigits | T5_a10 | 0.0788 | 0.0695 | +0.0093 | 290 / 226 | 1.165x |
| PenDigits | T10_a10 | 0.0394 | 0.0352 | +0.0042 | 757 / 734 | 1.119x |
| PenDigits | T5_a5 | 0.3552 | 0.3345 | +0.0207 | 827 / 831 | 1.062x |
| USPS | T5_a10 | 0.0774 | 0.0668 | +0.0107 | 737 / 858 | 1.160x |
| WineQualityWhite | T5_a5 | 0.2805 | 0.2343 | +0.0462 | 1645 / 1545 | 1.198x |

- CandidateB shifts occupancy by **0.0116** on average (absolute) and its sparse-count storage is **1.151x** that of a random mapping. **CandidateB measurably changes memory cost**, which should be weighed alongside its accuracy effect.

## Surviving CandidateB effect (post-hoc, read from Step 13)

**These figures are post-hoc** and are *read from* `results/inference_rule_diagnostics_details.csv` (Step 13, 55 splits x 100 random mappings). Nothing here was re-run; Step 14 established that recomputing would reproduce identical numbers. The sign test is a simple paired summary over splits, **not** a pre-registered hypothesis test.

| rule | mean gap | median | splits beating random mean | cells positive | sign-test p (one-sided) |
|---|--:|--:|:--:|:--:|--:|
| `binary_argmax` | +0.0393 | +0.0204 | 38/55 | 7/11 | 0.0032 |
| `count_log` | +0.0128 | +0.0085 | 48/55 | 10/11 | 6.5e-09 |
| `bleaching` | +0.0217 | +0.0121 | 46/55 | 11/11 | 2.2e-07 |

**`count_log` per cell:** LetterRecognition T10_a10 +0.0393, LetterRecognition T5_a10 +0.0403, OptDigits T5_a10 +0.0124, PenDigits T10_a10 +0.0063, PenDigits T5_a5 +0.0083, Satimage T5_a10 +0.0111, Satimage T5_a5 +0.0040, Spambase T5_a10 -0.0006, Spambase T5_a5 +0.0014, USPS T5_a10 +0.0109, WineQualityWhite T5_a5 +0.0073

**`bleaching` per cell:** LetterRecognition T10_a10 +0.0686, LetterRecognition T5_a10 +0.0713, OptDigits T5_a10 +0.0141, PenDigits T10_a10 +0.0046, PenDigits T5_a5 +0.0091, Satimage T5_a10 +0.0041, Satimage T5_a5 +0.0016, Spambase T5_a10 +0.0061, Spambase T5_a5 +0.0009, USPS T5_a10 +0.0180, WineQualityWhite T5_a5 +0.0406

- **Smaller, but markedly more consistent.** Under the binary rule the apparent effect is **+0.0393**; under `count_log` it is **+0.0128** — about **32%** of it. But it is *more* reliable, not less: **48/55** splits and **10/11** cells positive under `count_log`, versus 38/55 and 7/11 under binary.
- `bleaching` is positive in **11/11** cells (mean +0.0217) — every cell, including the ones binary inference called failures.
- **This is the opposite of the worry.** The concern going into Step 15 was that Candidate B's effect might be an artifact that dissolves under sound inference. It shrinks, but it becomes *more* uniformly positive — the binary rule was inflating the effect's **size** while degrading its **consistency** (it manufactured both the big Letter wins and the Satimage 'failure').
- **Consistency of sign is not importance of size.** A reliably positive +0.01-0.04 is real but modest, and the sign test only asks whether the direction is chance — it says nothing about whether the magnitude is worth a QUBO/QC pipeline. That remains the strategic question raised in the Step-14 memo, and these numbers do not settle it.

## Limitations

- **Transparent estimates, not an implementation.** Real cost depends on layout, alignment and any index structure; the grouped estimate omits per-group headers. Deliberately not over-engineered — no entropy coding or quantisation is modelled, either of which could shrink count memory further.
- Storage is measured for **these cells only**; it scales with `n_classes * R * 2^a`, so conclusions do not transfer to much larger `a`.
- The effect-size section is **post-hoc** on Step-13 diagnostics (see below).
- Classical only; **does not validate the SA-QUBO route** or a quantum implementation.

## Next recommended step

The Step-14 memo listed three open decisions. This step closes one of them and sharpens a second:

1. **Storage (closed enough to act on):** the objection to `count_log` is real but bounded (~2x at a=10, ~3-5x at a=5) and does not override the validity argument. The Step-14 recommendation (Option 3: `count_log` primary, binary retained and labelled) stands, now with a measured cost attached. Any compression claim must quote that cost and must **not** assume `uint8` counters.
2. **Still open, and now the binding question:** *is a reliably-positive but small (+0.01-0.04) assignment effect worth a QUBO/QC pipeline?* Step 15 makes this sharper rather than easier — the effect is more trustworthy than the binary numbers suggested, and smaller. This is a strategic call for the author; no further experiment will answer it.
3. **Still open (author's call, unchanged):** what the QC ambition actually is — solving the assignment QUBO on an annealer (inference-agnostic; count memory costs the QC route nothing) versus representing the WiSARD model itself on quantum/reversible hardware (where the ~2-5x count overhead and the 16-bit counter requirement are real design constraints).

If (2) is answered 'yes', the natural Step 16 is to re-run the Step-7/8 assignment comparison under `count_log` as the primary basis, re-basing the Steps 8-12 interpretation. If 'no', the honest move is to write up the negative/limited result — including that the binary protocol inflated the effect — rather than extend the pipeline. **Do not** resume a-tuple-aware objective work, Candidate B tuning, or SA-QUBO tuning before (2) is settled.

*Generated 2026-07-15. Runtime 242.7s. Audit only (no test data used). `src/qubo_wizard/` untouched; no quantum-advantage claim.*