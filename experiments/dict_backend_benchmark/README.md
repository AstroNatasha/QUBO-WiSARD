# RAM nodes as a dictionary: hash map vs sorted arrays

Answers the question of whether the WiSARD used throughout the paper should store each
RAM node as a literal dictionary (a hash map, address → count) instead of the two parallel
sorted arrays with binary search that `SparseRAMMemory` uses.

Both are sparse associative storage: only the addresses observed during training are kept,
and an unseen address returns 0, exactly as the dense `2^a` table would have held. They
differ only in layout and lookup, so the model, its accuracy and the statistics that feed
the QUBO are unaffected by the choice.

## Protocol

Paper's tabular protocol, unchanged: Gaussian thermometer `T=20`, `address_size=20`,
binary response, `bleach=1`, stratified split with seed 42. Three datasets, three seeds.
Latency is measured on the full model and at `kappa=0.6`, because inference cost depends on
how many nodes are active rather than on which ones; the mask is drawn at random, since a
QUBO mask and a random mask of the same size cost the same to evaluate.

Reproduce with `python run_dict_benchmark.py`.

## Result

Predictions were **identical in every cell**, which is the correctness check: the two
backends hold the same content and the substitution changes nothing observable about the
model.

| | sorted arrays | dict | ratio |
|---|---|---|---|
| Bytes per stored entry | 6.00 | 67.54 | **11.3× larger** |
| Latency, PenDigits | 5.88 µs/sample | 18.68 µs/sample | **3.1× slower** |
| Latency, Letter Recognition | 14.04 µs/sample | 48.42 µs/sample | **3.4× slower** |
| Latency, Satimage | 9.59 µs/sample | 26.56 µs/sample | **2.7× slower** |

Latencies are for the full model; the ratios hold at `kappa=0.6` as well (2.6× to 3.4×).

The dictionary is worse on both axes, so the sorted-array layout is the right choice here
and the paper's cost figures are the favourable ones rather than the convenient ones.

## What the numbers do and do not establish

The **size** result is close to intrinsic. Six bytes per entry is a packed `uint32` key plus
a `uint16` count, and that is the figure the manuscript's cost table uses. A Python `dict`
spends about 68 bytes per entry on the hash table and the boxed integer objects. A compiled
hash map would sit between the two, not at either end: a C++ `unordered_map<uint32,uint16>`
still carries bucket and node overhead well above six bytes, so a dictionary-based node
would remain several times larger however it is written.

The **latency** result is not a clean statement about hashing. It compares a Python-level
loop over addresses against `np.searchsorted`, which is vectorised C over a whole batch. The
asymmetry is unavoidable in this codebase, because a dict cannot be probed with a single
vectorised call, and it is the reason the gap is a factor of three rather than something
smaller. It says the dictionary is the wrong choice *in a NumPy implementation*; it does not
say that hashing is slower than binary search in general. A compiled implementation with
O(1) probes, such as the `unordered_map` nodes in wisardpkg, could plausibly reverse the
latency ordering while keeping the size ordering.

So the honest summary is that the arrays win decisively on memory, win by roughly 3× on
latency in this implementation, and that settling the latency question for a compiled
hash map would require a compiled comparison this benchmark does not attempt.

## Files

- `run_dict_benchmark.py` — the benchmark, including the drop-in `DictRAMMemory`
- `dict_backend_detailed.csv` — one row per (dataset, seed, backend, budget)
- `dict_backend_summary.csv` — means per (dataset, backend, budget)
- `dict_backend.log` — run log
