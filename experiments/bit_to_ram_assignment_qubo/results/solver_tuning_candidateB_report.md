# Candidate B QUBO — Solver/Penalty Tuning (Step 6)

**This is a solver diagnostic, not a final benchmark and not a hyperparameter-selection protocol.** Step 5 found that SA on the penalized assignment QUBO underperformed feasible-space local search for the Candidate B (class-aware MI) objective. Here we sweep the penalty weight `lambda` and the annealing budget (`num_reads`, `num_sweeps`) to see whether SA can recover mappings competitive with local search and high-percentile versus random. **'Best by Candidate B score' is the fair, objective-based solver selection; 'best by test accuracy' is DIAGNOSTIC ONLY** — the test set must not choose solver settings. No quantum-advantage or general-improvement claim.

## Setup

- dataset: PenDigits; splits [0, 1] (stratified, train-only encoder + Candidate B fitting; test accuracy)
- uniform thermometer T=5; d_eff=80; a=5; R=16; binary WiSARD response
- objective: **CandidateB ClassRewardOnly** — minimize within-RAM `-S_B` (equivalently maximize within-RAM Candidate B score); higher within-RAM S_B is better
- grid: lambda in [10, 20, 50, 100] at (reads=300, sweeps=3000); budget sweep at lambda=50: (reads,sweeps) in [(1000, 3000), (300, 10000)]. reads=3000 and the (1000,10000) corner were **pruned** for runtime (calibration: ~40s at 300x3000, ~145s at 1000x3000 or 300x10000).
- baselines per split: 50 random mappings; local-search ClassRewardOnly. The lambda=10, (300,3000) SA point serves as the default-SA reference.

## Results per split

### Split 0

- Random (n=50): accuracy mean **0.6887**, best 0.7584, worst 0.6124; mean Candidate B score 81.98.
- LocalSearch (reference): Candidate B score **86.844**, accuracy **0.7147**, percentile-rank 80.0 within random.
- SA feasible in **6/6** grid settings.

| lambda | reads | sweeps | feasible | Candidate B | redundancy | accuracy | pct-rank | time (s) |
|--:|--:|--:|:--:|--:|--:|--:|--:|--:|
| 10 | 300 | 3000 | True | 83.90 | 26.50 | 0.6718 | 28.0 | 41.3 |
| 20 | 300 | 3000 | True | 83.40 | 27.28 | 0.7034 | 70.0 | 42.4 |
| 50 | 300 | 3000 | True | 83.93 | 25.08 | 0.6823 | 36.0 | 43.1 |
| 100 | 300 | 3000 | True | 83.64 | 24.81 | 0.7045 | 74.0 | 42.8 |
| 50 | 1000 | 3000 | True | 83.93 | 25.08 | 0.6823 | 36.0 | 145.7 |
| 50 | 300 | 10000 | True | 83.71 | 24.72 | 0.6976 | 58.0 | 145.2 |

- **Best SA by Candidate B score (fair):** lambda=50, reads=300, sweeps=3000 -> Candidate B 83.93, accuracy 0.6823, percentile-rank 36.0. (vs LocalSearch Candidate B 86.844.)
- Best SA by test accuracy (**diagnostic only**): lambda=100, reads=300, sweeps=3000 -> accuracy 0.7045, percentile-rank 74.0.
- Best-by-cB SA vs random: mean 0.6887, best 0.7584 -> does not beat mean, does not beat best.
- Best-by-cB SA vs LocalSearch: Candidate B 83.93 vs 86.844 (< LS); accuracy 0.6823 vs 0.7147.

### Split 1

- Random (n=50): accuracy mean **0.6909**, best 0.7431, worst 0.6201; mean Candidate B score 81.81.
- LocalSearch (reference): Candidate B score **86.5828**, accuracy **0.7125**, percentile-rank 86.0 within random.
- SA feasible in **6/6** grid settings.

| lambda | reads | sweeps | feasible | Candidate B | redundancy | accuracy | pct-rank | time (s) |
|--:|--:|--:|:--:|--:|--:|--:|--:|--:|
| 10 | 300 | 3000 | True | 83.45 | 25.02 | 0.6641 | 12.0 | 44.1 |
| 20 | 300 | 3000 | True | 83.72 | 26.30 | 0.7311 | 92.0 | 44.7 |
| 50 | 300 | 3000 | True | 83.50 | 26.21 | 0.7060 | 72.0 | 44.4 |
| 100 | 300 | 3000 | True | 83.45 | 24.95 | 0.6903 | 50.0 | 44.2 |
| 50 | 1000 | 3000 | True | 84.05 | 24.64 | 0.7220 | 90.0 | 148.6 |
| 50 | 300 | 10000 | True | 83.54 | 25.23 | 0.6568 | 10.0 | 145.1 |

- **Best SA by Candidate B score (fair):** lambda=50, reads=1000, sweeps=3000 -> Candidate B 84.0495, accuracy 0.722, percentile-rank 90.0. (vs LocalSearch Candidate B 86.5828.)
- Best SA by test accuracy (**diagnostic only**): lambda=20, reads=300, sweeps=3000 -> accuracy 0.7311, percentile-rank 92.0.
- Best-by-cB SA vs random: mean 0.6909, best 0.7431 -> beats mean, does not beat best.
- Best-by-cB SA vs LocalSearch: Candidate B 84.0495 vs 86.5828 (< LS); accuracy 0.722 vs 0.7125.

## Solver observations

- **Penalty (lambda) effect** at (reads=300, sweeps=3000): 8/8 feasible; all lambda values feasible. Objective by lambda: lam10: cB~83.67, lam20: cB~83.56, lam50: cB~83.72, lam100: cB~83.55.
- **Budget effect** at lambda=50 (across splits): (reads=300,sweeps=3000): cB~83.93; (reads=1000,sweeps=3000): cB~83.93; (reads=300,sweeps=10000): cB~83.7058; (reads=300,sweeps=3000): cB~83.5044; (reads=1000,sweeps=3000): cB~84.0495; (reads=300,sweeps=10000): cB~83.5356. Larger reads/sweeps increase the objective if cB rises with budget; otherwise the base budget already suffices.
- **Did SA become competitive with local search on the objective?** In 0/2 split(s), the best SA (by Candidate B score) matched or exceeded the local-search Candidate B score. SA still trails local search on the objective in at least one split.

## Interpretation (cautious)

- All numbers are diagnostic of the *solver*, on 2 PenDigits splits. Solver settings are compared by the **Candidate B objective** (leakage-free); accuracy is reported only to see whether a better-optimized objective coincides with higher accuracy.
- No solver setting is 'selected' for downstream use here; picking `lambda`/budget by test accuracy would be leakage and is explicitly avoided.

## Limitations

- 2 splits, 1 dataset, 1 objective (ClassRewardOnly); pruned grid (no reads=3000, no (1000,10000)).
- Classical SA only; no quantum hardware; local search remains a strong feasible-space reference.

## Next recommended step

If a feasible SA setting matches local search on the Candidate B objective, the QUBO route is viable and can be scaled (more splits/datasets) at that setting; if SA still trails local search even at higher budget, prefer local search for the objective study, or reconsider the QUBO encoding (e.g. constraint handling) before investing more in SA. Keep instances small enough for SA and exact verification.

*Generated 2026-07-14. Total runtime 936.7s. Solver diagnostic; classical SA only; `src/qubo_wizard/` untouched; no quantum-advantage claim.*