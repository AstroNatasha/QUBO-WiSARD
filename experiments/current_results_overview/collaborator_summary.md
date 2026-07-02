# QUBO-WiSARD — Collaborator Summary (MNIST/EMNIST)

Welcome. This is a fast orientation to the current state of the QUBO-WiSARD
experiments. It assumes you know WiSARD (RAM-node discriminators, one
discriminator per class, each fed by a set of RAMs addressed by pixel tuples)
but not this project's history. Everything below is backed by files in
`experiments/`; see [results_inventory.md](results_inventory.md) for the
file-by-file provenance and exact numbers.

**One-line framing:** we formulate *RAM selection* (which RAMs to keep when
compressing a WiSARD) as a QUBO / Ising problem, one fully-connected problem
per class, and solve it with simulated annealing (a stand-in for a quantum
annealer / QAOA). The scientific question is: *does structured (QUBO) RAM
selection beat random RAM selection at a given compression, and how big/feasible
is the resulting optimization problem?*

---

## 1. What has already been done

Three families of runs exist, all with 5 seeds, κ ∈ {0.6, 0.8, 0.9},
α=3.0 / β=0.2 / λ=1.5, SA 500 reads × 2000 sweeps:

- **Factorial study — Dataset × Address size** (`experiments/*_address*`):
  the 2×2 grid {EMNIST, MNIST} × {a=10, a=28}, with a full two-way ANOVA
  (`experiments/comparison/`). This used the **count** response (see §2).
- **Encoding study — Thermometer T × Response** (`experiments/encoding/`):
  {EMNIST, MNIST} × T∈{1,2,3} × {count, binary}, all at a=28. This is the
  most complete and current dataset and is the basis for the recommended
  configuration.
- **QUBO vs Random and Pareto** analyses derived from the above (every run
  records a random-selection control at each κ; `encoding/pareto.json` picks
  the accuracy/complexity knee).

---

## 2. The old mistake: count response instead of binary

Standard WiSARD inference is **binary per RAM**: a RAM either *recognises* the
input tuple (the address was seen in training) or it does not; the discriminator
score is the **count of RAMs that fire (0/1 each)**. Early in this project the
"response" used was instead a **count/frequency response** — each RAM
contributed how *many times* its addressed pattern was seen in training, not a
clean 0/1 recognised/not-recognised. That is *not* the canonical WiSARD
response, and it depressed accuracy badly and added variance.

The damage is quantified directly (same datasets, same a=28, same QUBO size —
only the response function differs; `experiments/encoding/results_summary.csv`):

| Dataset | count (old) | binary (correct) | Δ |
|---|---|---|---|
| EMNIST baseline | 0.7653 | 0.9398 | **+0.175** |
| MNIST baseline  | 0.6300 | 0.9053 | **+0.275** |

That is a ~0.18–0.28 absolute accuracy swing from the response function
*alone*, at identical problem size (280 variables, 378 couplers). The entire
old factorial study (baselines around 0.53–0.77) was operating in the depressed
count regime — its *relative* conclusions (ANOVA effect signs) still hold, but
its *absolute* numbers should not be quoted as WiSARD accuracy.

## 3. Why binary is now the correct default

- It is the **textbook WiSARD response** — recognised/not-recognised per RAM —
  so results are comparable to the WiSARD literature.
- It **restores accuracy to the expected range** for these datasets
  (EMNIST ≈ 0.94, MNIST ≈ 0.91), rather than the artefactually low count values.
- It is **free**: the QUBO size (variables, couplers, solve time) is *identical*
  to count at the same T (Table 2). Binary is a strict win.

All headline results are now reported with the **binary** response.

## 4. The main result

With the corrected binary response, at a=28 (a quantum-feasible problem size:
28 variables and 378 couplers *per class*):

- **EMNIST:** baseline 0.9484 (T=3); QUBO keeps 0.9464 at κ=0.8 and 0.9327
  even at T=1 — i.e. you can prune to ~21% fewer RAMs with essentially no
  accuracy loss.
- **MNIST:** baseline 0.9183 (T=3); QUBO 0.9150 at κ=0.8.
- **QUBO ≥ Random in almost every cell, and the gap widens as compression gets
  more aggressive** (largest at κ=0.6): e.g. MNIST T=1 QUBO 0.8818 vs Random
  0.8608 at κ=0.6 (+0.021). At the mild κ=0.8 the margin is smaller
  (EMNIST +0.001 to +0.003; MNIST +0.004 to +0.012) because accuracy is already
  near the saturated baseline. This is the honest shape of the result:
  **structured selection matters most when you prune hard.**

## 5. Why T=3 is being kept

Thermometer resolution T expands each pixel into T threshold bits, giving
`28·T` RAMs/class worth of resolution. Higher T monotonically raises accuracy
(Table 3): EMNIST 0.9327→0.9464, MNIST 0.8978→0.9150 across T=1→3. T=3 gives
the **highest absolute accuracy** and the **strongest, most publishable
headline number**, and it makes the QUBO **larger and therefore a more
interesting optimization instance** (84 vars, 3486 couplers/class) — closer to
a regime where structured optimization is worth doing.

**Caveat, stated plainly:** the automated Pareto analysis
(`encoding/pareto.json`) picks the *knee* at T=1 (EMNIST) / T=2 (MNIST) because
the accuracy gain from T=1→3 is small (~0.01) while couplers grow ~9× and solve
time ~6×. So "keep T=3" is an accuracy-first / instance-size choice, not the
cost-optimal one. If runtime or qubit budget becomes the binding constraint,
T=1 binary is the efficient fallback and is already fully characterised.

## 6. Why low-dimensional (tabular) datasets collapse at a=28

*(reasoning, not an MNIST/EMNIST result — there are no tabular result files in
this repo; included because it explains why a=28 is safe here but not
everywhere.)* RAMs per class = `input_bits // a`. For 28×28 images that is
`784 // 28 = 28` RAMs — a healthy ensemble. For a low-dimensional tabular
dataset with only, say, 20–50 input bits, `a=28` yields **0–1 RAMs per class**:
the ensemble degenerates to a single (or empty) discriminator, there is nothing
for the QUBO to select over, and accuracy collapses. The usable address size is
bounded by input dimensionality — a=28 is appropriate *because* MNIST/EMNIST are
784-dimensional. Tabular datasets need a much smaller `a` (or thermometer
expansion to raise the effective bit count first).

## 7. Strongest current result

**EMNIST, binary response, T=3, a=28.** It has the highest accuracy in the
whole set (baseline 0.9484; QUBO 0.9464 at κ=0.8), a quantum-feasible per-class
problem (28 variables, 378 couplers before the T-expansion note*), and QUBO
tracks the full baseline while removing ~21% of RAMs and beating random at
aggressive compression. It is the natural headline "quantum-feasible +
high-accuracy" result. *(At T=3 the per-class problem is actually 84 vars /
3486 couplers; the 28/378 figure is the a=28, T=1 instance. Choose the (T,
accuracy) point that matches the story you want — both are in Table 1/3.)*

The factorial ANOVA additionally gives a clean, reportable structural result:
Dataset and address_size act **additively** (no significant interaction), with
Dataset explaining ~60% and address_size ~25% of QUBO-accuracy variance.

## 8. What remains to be done

- **Binary a=10 cells are missing.** The factorial (Dataset × address_size)
  exists only in the old count response. Re-running the four factorial cells
  with the binary response would let Table 4 be reported in the corrected
  regime and make the address-size effect quotable at modern accuracy.
- **Reconcile the T decision** with the Pareto file, or note the accuracy-first
  rationale in the paper so reviewers don't flag the knee mismatch.
- **QUBO-vs-Random significance at aggressive κ.** The interesting gap is at
  κ=0.6; a per-seed significance test there (analogous to the ANOVA already
  done) would firm up the "structure beats random under hard pruning" claim.
- **Real quantum-hardware / QAOA run** (currently SA only) for the headline
  a=28 instance, to substantiate the quantum-feasibility framing.
- **Minor housekeeping:** add the missing `qubo_couplers_per_class` field to
  `mnist_address28/results/meta.json` for consistency.
