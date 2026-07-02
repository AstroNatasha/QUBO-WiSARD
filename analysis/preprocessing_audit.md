# WiSARD Preprocessing Audit — raw image → WiSARD input

**Scope:** read-only inspection. No code modified. Line numbers reflect the
current tree.

## 1. How images are converted into binary vectors

The pipeline (per dataset loader, e.g. [`load_dataset`](../experiments/run_protocol.py) in `experiments/run_protocol.py`):

1. `torchvision` returns each image; `transforms.ToTensor()` scales pixels to
   `[0,1]` (`run_protocol.py:201`).
2. Each image is flattened: `img.numpy().reshape(-1)` → a 784-D float vector
   (`run_protocol.py:212`).
3. **Single global fixed threshold**: `X = (X_f > threshold)` with
   `threshold = cfg["dataset"]["threshold"] = 0.15` (`run_protocol.py:187, 218–219`).
   One output bit per pixel: `1` if intensity > 0.15, else `0`.

This identical pattern appears in every experiment loader:
`exp02_emnist_baseline.py:79–80`, `exp03_validate_qubo_components.py:97–98`,
`exp04_qubo_pipeline.py:120–121`, `exp05_emnist_k_sweep.py:116–117`,
`exp07_solver_comparison.py:139–140`. The threshold is `0.15` in every config
(`configs/default.yaml:9` and all four `experiments/*/config.yaml`).

## 2. Which technique is used

| Technique | Present? | Evidence |
|---|---|---|
| Simple **global thresholding** | **YES** | `(X_f > threshold)` |
| **Fixed** threshold (not learned, not per-image) | **YES** | constant `0.15` from config |
| Per-image / adaptive / Otsu threshold | No | no such code anywhere |
| **Thermometer / unary encoding** | **No** | 1 bit per pixel only; no expansion |
| **Bleaching** | **No** | see scoring below |
| Other encoding | No | grep for `thermomet|bleach|otsu|unary|adaptive` finds nothing |

**Scoring / response function (a related deviation).** Standard WiSARD scores a
class by the *number of RAMs that fired*, where a RAM fires if the accessed
address was written during training (binary `count > 0`), optionally with
**bleaching** (`count ≥ b`). Our implementation instead **sums the raw access
counts**: `fit` stores per-address counts (`wisard.py:286–287`), and
`_scores_batch` accumulates those counts directly
(`wisard.py:313`: `scores += self.memory.all_classes(ram_id, addr).T`), with
`predict` taking the arg-max (`wisard.py:368`). So the response is a
frequency-weighted sum, **not** the canonical binary/bleaching response. There is
no bleaching parameter `b` in the model.

(One fallback path, the sklearn-`digits` loaders, uses
`Binarizer(threshold=8)` on 0–16 pixel values — `exp02/03/04.py` — but the
MNIST/EMNIST experiments do not use it.)

## 3. Final input dimensionality

**784 bits** (28×28×1). One bit per pixel, no expansion. `X_train.shape == (16000, 784)`.

## 4. How input size is computed

Implicitly, from the flattened binary array: `input_size = X_train.shape[1] = 784`
(passed to `WiSARD(input_size=…)` in `run_one`, `run_protocol.py`). It is **not** a
configured value; it is whatever the flattened image width is. With 1 bit/pixel
that is exactly `28*28 = 784`.

## 5. How `address_size` interacts with input size

In `WiSARD.__init__` (`wisard.py:189–190`):
```
usable  = (input_size // address_size) * address_size
n_rams  = usable // address_size = input_size // address_size
```
So `R = ⌊784 / a⌋`, and any leftover bits are **discarded**:
- `a = 10` → `R = 78` RAMs, **4 bits discarded** (78×10 = 780; 784−780 = 4).
- `a = 28` → `R = 28` RAMs, 0 discarded (28×28 = 784).

Each RAM reads `a` randomly-permuted bits and forms a `2^a`-way address. This is
the coupling that the paper's QUBO-size argument depends on: `R = ⌊d/a⌋` with
`d = 784`. **It is specific to the 1-bit encoding** — see §7.

## 6. Does this match standard MNIST/EMNIST WiSARD practice?

**Partially, and on the weak end.** Global fixed thresholding to 1 bit/pixel is a
*valid, minimal* WiSARD front-end and is sometimes used as a baseline, but it is
**not** the configuration used to obtain competitive accuracy on MNIST/EMNIST in
the weightless-NN literature. The standard high-accuracy recipe differs from ours
on three axes: encoding (thermometer vs 1-bit), response (bleaching vs raw-count
sum), and per-dataset threshold tuning.

### Comparison to literature (qualitative; exact numbers vary by study)

| Aspect | Common practice (MNIST/EMNIST) | Ours |
|---|---|---|
| Pixel encoding | **Thermometer (unary)**, intensity → multiple ordered bits | 1 bit, single threshold |
| Thermometer resolution `T` | a handful of levels (commonly ~2–16; sometimes more) | `T = 1` (none) |
| Threshold | per-dataset / per-pixel mean / Otsu | fixed `0.15`, shared across datasets |
| Tuple size `a` (address size) | commonly ~16–32 for MNIST | 10 and 28 (28 is in range) |
| Response | binary fire-count, often with **bleaching** | raw count sum, no bleaching |
| Reported baseline accuracy | typically ~90–95% on MNIST with a good config | 0.53 (a=10) / 0.63 (a=28) on MNIST; 0.67 / 0.77 on EMNIST |

Our MNIST baselines (0.53–0.63) sit far below the ~90%+ commonly reported for
well-configured WiSARD, which is strong circumstantial evidence that **the
encoding/response front-end — not the QUBO selection — is the dominant accuracy
limiter.** References in the project bib that reflect standard practice:
`deGregorio2018experimental`, `lima2019wisardpkg` (wisardpkg, which ships
thermometer encoders and bleaching).

## 7. Interaction with the QUBO-size narrative (important)

The manuscript's headline identity "`a=28 → R=28 → 280 QUBO variables`" assumes
`d = 784` (1 bit/pixel). With thermometer resolution `T`, the effective input is
`d_eff = 784·T`, so `R = ⌊784·T / a⌋`. To keep the QUBO small at higher `T`, the
address size must be scaled up roughly proportionally to `T`. Therefore **any
change to the encoding requires re-deriving R and the QUBO size**, and the
Pareto/quantum-feasibility argument must be recomputed (the *direction* of the
address-size effect may well survive, but the specific counts will not).

---

# Technical report

## What our implementation does
A minimal WiSARD front-end: `ToTensor → flatten(784) → (pixel > 0.15)` giving one
bit per pixel, a random fixed bit-to-RAM permutation with `R = ⌊784/a⌋` (4 bits
dropped at `a=10`), and a **count-sum** response with no bleaching. The same fixed
threshold `0.15` is used for both EMNIST and MNIST.

## Is it consistent with standard practice?
It is a legitimate but **deliberately simplified** configuration. It omits the
three ingredients most responsible for competitive WiSARD accuracy on these
datasets — thermometer encoding, bleaching, and per-dataset thresholding — and it
uses a non-canonical raw-count response. The low absolute MNIST accuracy is
consistent with this being the binding constraint.

## Recommended changes (in expected order of impact)
1. **Thermometer encoding** (largest expected gain). Encode each pixel into `T`
   ordered bits. Start with `T ∈ {2,4,8}`; expect a substantial MNIST jump.
2. **Bleaching / binary response.** Replace the raw-count sum with a fire-count
   (`count > 0`) and add a tunable bleaching threshold `b`; sweep `b` on
   validation.
3. **Per-dataset threshold** (or Otsu / per-pixel mean) instead of a shared
   `0.15`. Smaller gain than (1)–(2) but removes a known confound (already flagged
   as a paper limitation).
4. **Re-tune `a`** jointly with `T`, since `R = ⌊784·T/a⌋` changes.

## Which experiments to run first
- **E1 — Encoding ablation (highest priority, cheap):** baseline accuracy vs
  thermometer resolution `T ∈ {1(current),2,4,8,16}` at a fixed `a`, both
  datasets, 5 seeds. Isolates the encoding effect.
- **E2 — Response ablation:** raw-count vs binary(`>0`) vs bleaching (sweep `b`),
  fixed encoding. Cheap, decides the scoring function.
- **E3 — `a` sweep under the chosen encoding:** re-establish the
  accuracy-vs-QUBO-size relationship and recompute `R`, variables, couplers.
- **E4 (optional) — threshold/Otsu** comparison once `T` is fixed.

## Which experiments are unnecessary right now
- **Re-running the full QUBO factorial or tuning `α,β,λ`** before the encoding is
  fixed — absolute accuracies are encoding-limited, so this is premature.
- **Increasing seed counts beyond ~5** for encoding screening — variance is
  already adequate to rank encodings.
- **Any quantum-hardware / solver-comparison runs** — out of scope until the
  front-end is settled.

## Bottom line
The QUBO-selection machinery is sound and the factorial *direction* (larger `a`
helps and shrinks the problem) is likely robust, but the **preprocessing
front-end is the simplified, accuracy-limiting part** and is the right place to
invest next. Fixing the encoding will also force a recomputation of the QUBO-size
figures in the manuscript.
