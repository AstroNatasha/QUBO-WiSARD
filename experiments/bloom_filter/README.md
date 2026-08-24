# Bloom filter RAM nodes

Replaces the exact lookup in each RAM node with a Bloom filter, following Bloom WiSARD
(Santiago et al., ESANN 2019; Neurocomputing 416, 2020). `bloom_memory.py` is a drop-in
backend for `qubo_wizard.wisard`, using H3 hashing as in BTHOWeN, with the filter length
`m` fixed per node — the hardware-realistic choice, and the one that lets false-positive
rate be swept as a controlled variable.

Unlike the dictionary backend in `../dict_backend_benchmark/`, this is **not** an
equivalence. A Bloom filter admits false positives, so the model itself changes and every
reference number has to be recomputed inside the Bloom regime rather than borrowed from
the exact one.

Only `response="binary"` with `bleach=1` is supported: a plain Bloom filter answers set
membership and cannot return a count. The paper's protocol already uses exactly that, so
the substitution is clean rather than approximate.

## Phase 1 — is it correctly implemented?

`python validate_bloom.py`. Two invariants, both of which must hold before any downstream
number is trustworthy.

**No false negatives.** Every address inserted during training must test positive. Across
the three tabular datasets, three seeds and five filter sizes, **1,570,190 inserted
addresses were re-queried and none was missing.** This is the property that defines a Bloom
filter and the first place an error in the H3 hashing would appear.

**Empirical false-positive rate matches theory**, $(1 - e^{-kn/m})^k$, probed with
addresses that were never inserted:

| `m` (bits/node) | empirical | theoretical | ratio | mean fill |
|---|---|---|---|---|
| 256 | 0.5256 | 0.5267 | 0.998 | 0.832 |
| 512 | 0.1765 | 0.1788 | 0.987 | 0.611 |
| 1024 | 0.0338 | 0.0336 | 1.008 | 0.388 |
| 2048 | 0.0040 | 0.0040 | 0.997 | 0.221 |
| 4096 | 0.00035 | 0.00036 | 0.990 | 0.118 |

Largest deviation 1.3%, so the `k = 4` hashes behave as independent.

## What the substitution costs and buys

With roughly 125–139 addresses per (class, RAM) pair on these datasets, `k = 4`:

| dataset | `m` | FP rate | exact acc | Bloom acc | drop | size vs exact |
|---|---|---|---|---|---|---|
| PenDigits | 512 | 0.171 | 0.9869 | 0.9766 | 0.0103 | 11.8× smaller |
| | 1024 | 0.035 | 0.9869 | 0.9865 | 0.0004 | 5.9× |
| | 2048 | 0.004 | 0.9869 | 0.9871 | −0.0002 | 3.0× |
| Letter Recognition | 512 | 0.196 | 0.9146 | 0.8696 | 0.0450 | 13.0× |
| | 1024 | 0.036 | 0.9146 | 0.9062 | 0.0084 | 6.5× |
| | 2048 | 0.004 | 0.9146 | 0.9135 | 0.0011 | 3.3× |
| Satimage | 512 | 0.163 | 0.8926 | 0.8835 | 0.0091 | 11.7× |
| | 1024 | 0.031 | 0.8926 | 0.8926 | 0.0000 | 5.8× |
| | 2048 | 0.004 | 0.8926 | 0.8924 | 0.0002 | 2.9× |

At `m = 1024` the model is between 5.8× and 6.5× smaller for an accuracy cost between
0.0000 and 0.0084, which reproduces the Bloom WiSARD result on this protocol.

Letter Recognition is by far the most sensitive to false positives: at `m = 256` it loses
0.2245 against 0.0961 for PenDigits and 0.0564 for Satimage. It has 26 discriminators
against 10 and 6, so a spurious hit has more competing classes in which to fire, and the
scores of the wrong discriminators are inflated more often.

At `m = 2048` two of the three datasets are marginally *better* under the Bloom filter than
under exact lookup (−0.0002 on PenDigits, −0.0002 at `m = 4096` on Satimage). That is the
direction Santiago et al. describe, where false positives act like dropout, but the
magnitude here is far too small to claim it from three seeds. It is noted, not asserted.

## Files

- `bloom_memory.py` — the backend, plus false-positive rate helpers
- `validate_bloom.py` — Phase 1
- `bloom_validation.csv` / `.log` — results
