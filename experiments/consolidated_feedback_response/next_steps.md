# QUBO-WiSARD — Recommended Next Steps

Ordered plan. **Consolidation before expansion — do not run more datasets before the current results are written up.**

### 1. Finalize consolidated tables and figures
Lock the consolidated table (`consolidated_summary_table.*`) and the five summary figures as the canonical cross-protocol reference. One image block, one tabular block, clearly labelled.

### 2. Write the methodology section with the two protocols separated
Document the image protocol (T=3, a=28) and the tabular protocol (T=20, a=20) as **distinct** front-ends over the *same* QUBO formulation. Explain why the image config collapses on tabular data (R≤3) and why larger T / smaller a restores a non-trivial QUBO.

### 3. Add the statistical discussion for QUBO vs Random
Fold in the paired analysis (Wilcoxon + sign test + Cohen's d) with the honest n=5 caveat: two-sided p<0.05 is unreachable at 5 seeds, so lead with effect size and seed-level consistency. Headline: QUBO beats Random at 8/9 tabular settings (T=20), 5/5 seeds on Letter Recognition at every κ.

### 4. Implement Gaussian and distributive thermometer encodings (ablation)
Add a shared `encode(X_train, X, T, method)` selector (uniform/gaussian/distributive). Verify `uniform` reproduces current results bit-for-bit, then run the cost-controlled comparison: same T, a, seeds, κ, QUBO — only the threshold placement changes, so QUBO size is constant and any accuracy delta is pure encoding quality.

### 5. Later: hardware-oriented QUBO / Ising experiments
Once the encoding ablation is done, map the QUBOs to Ising form and explore annealing-hardware or SQA backends. This is a later phase, not a blocker for the paper.

### Explicitly NOT recommended now
- Running additional tabular datasets before the above is written up.
- Re-running T=15 or the image sweeps (results are final).
- Per-dataset hyperparameter tuning (breaks the clean comparison).
