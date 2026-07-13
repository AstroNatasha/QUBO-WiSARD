# `paper_fullpaper/` — Writing Log

Chronological log of content edits to the full-paper manuscript. Experiments are
**not** rerun and result files are **not** modified. Only manuscript `.tex` files
under `paper_fullpaper/` are edited.

---

## Pass 1 — Two-protocol methodology (2026-07-13)

**Goal:** replace the outdated single-protocol story (`T=3, a=28` applied to all
datasets) with the correct two-protocol story (image vs tabular), per the approved
plan and answers.

### Files changed
1. `paper_fullpaper/sections/04_experimental_methodology.tex` — **substantial rewrite**.
2. `paper_fullpaper/sections/02_background.tex` — **thermometer/encoding subsection
   rewritten** (other subsections untouched).

No other files were modified. `references.bib`, tables, figures, and all other
sections are unchanged.

### Main content updates

**`04_experimental_methodology.tex`:**
- Added `\label{sec:experimental}` (previously dangling from the introduction).
- **Framing:** states explicitly that QUBO-WiSARD is *post-training structural
  compression*, not an accuracy-improvement method over Full WiSARD.
- **Datasets (§Datasets):** replaced the 10-row placeholder table (which listed
  un-run datasets: Iris, Wine, Vehicle, Segment, Breast Cancer) with a **5-dataset
  table using real dimensions** — MNIST (784/10), EMNIST Digits (784/10), PenDigits
  (10,992/16/10), Letter Recognition (20,000/16/26), Satimage (6,430/36/6). Image
  sample counts marked as the $20{,}000/5{,}000$ subset ($^\dagger$). Extra datasets
  explicitly deferred to future work (§future), not claimed as results.
- **New §"Two Input-Encoding Protocols":** introduces
  $R=\lfloor d_{\mathrm{eff}}/a\rfloor$ (Eq.~ramcount), shows the image config
  collapses on tabular data ($R=1$), and adds a **protocol table** (`tab:protocols`):
  - IMAGE: MNIST/EMNIST, binary, **uniform thermometer $T=3$, $a=28$**, sparse, SA via
    `dwave-neal`.
  - TABULAR: PenDigits/Letter/Satimage, binary, **Gaussian thermometer $T=20$,
    $a=20$**, sparse, SA via `dwave-neal`.
  - Defines the three thermometer encodings (uniform / Gaussian / quantile), all
    train-fit, all $T$ bits/feature → **identical QUBO size**; Gaussian is the
    headline tabular default, Quantile a near-equivalent distribution-free
    alternative (not overstated).
  - Binary response retained and cited.
- **§WiSARD Configuration:** rewritten for the two protocols — image $R=84$; tabular
  $R=16$ (Pen/Letter), $R=36$ (Satimage); the $R\geq 10$ feasibility gate; sparse
  backend; **no per-dataset tuning**.
- **§Structural Optimization Protocol:** added the fixed QUBO coefficients
  ($\alpha=3.0,\beta=0.2,\lambda=1.5$), $k=\lfloor\kappa R\rfloor$, and SA settings
  ($500$ reads $\times 2000$ sweeps, `dwave-neal`); explicit "no quantum-advantage
  claim."
- **§Baselines:** sharpened Random as the decisive fixed-budget null model
  (representation vs selection); Full is an upper reference QUBO does not aim to beat.
- **§Evaluation Protocol:** documented the tabular stratified split (25% test, 20%
  val) and image subset split, 5 seeds, fixed partition across seeds.
- **§Evaluation Metrics:** reframed around the two axes — Full accuracy
  (representation), QUBO gain over Random (selection), QUBO loss vs Full (compression
  damage) — plus RAM reduction and QUBO size ($R$ vars, $R(R-1)/2$ couplers); added
  the $n=5$ caveat and the image opt-time-estimate caveat.

**`02_background.tex`:**
- Rewrote the **Thermometer Encoding** subsection: defines resolution $T$ *and*
  threshold placement (uniform / Gaussian / quantile), notes all variants share
  $d_{\mathrm{eff}}$/RAM/QUBO size at fixed $T$, and states the operating point is
  domain-dependent (image $T=3$ uniform; tabular high-$T$ data-adaptive), forward-
  referencing §protocols and §design. The WiSARD-response and QUBO/Ising subsections
  were left unchanged.

### Verification (no LaTeX toolchain available, so structural checks only)
- `\begin`/`\end` balanced in both edited files.
- All 4 new `\cite` keys (`lecun1998mnist`, `cohen2017emnist`, `aleksander1984wisard`,
  `neal2019`) resolve in `references.bib`.
- No **new** dangling `\ref` introduced; `sec:experimental` is now **defined** (one
  pre-existing dangling ref fixed).

### Remaining TODOs
- **Citations to add** (marked with `% TODO(cite)` in the text):
  - Thermometer / unary encoding reference for WiSARD inputs.
  - Gaussian thermometer and distributive/quantile thermometer references.
  - UCI/Statlog (and OpenML) sources for PenDigits, Letter Recognition, Satimage.
  - Replace placeholder bib keys `BTHOWeN`, `DASILVA201252` with real DWN/BTHOWeN and
    WNN references (`PRUNING`, `WISARD` placeholders still present too).
- **Image opt-time estimate:** carry the `†` caveat into the results tables/figures.
- **Section labels still missing** (pre-existing; resolve when each section is
  rewritten): `sec:method` (03), `sec:design` (05), `sec:results` (06),
  `sec:discussion` (07), `sec:related` (related_works), `sec:future` (a future-work
  section — currently only referenced). These produce `??` cross-refs until added.
- **Undefined float labels** referenced elsewhere (pre-existing, later passes):
  `fig:pipeline` (03), `fig:kappa_accuracy`, `fig:ablation` (06).

### Inconsistencies found (and how handled)
- **Un-run datasets in the blueprint tables** — the dataset placeholder table and
  `tables/main_benchmark.tex`/`dataset_plan.tex` list datasets never benchmarked.
  Handled in §04 by restricting the datasets table to the 5 run datasets and deferring
  the rest to future work. **`tables/dataset_plan.tex` and `tables/main_benchmark.tex`
  still contain the larger TBD list** and must be reconciled (or dropped) when the
  results section is rewritten — not touched in this pass.
- **`T=3, a=28` as a universal claim** — removed from §04 and §02; still present in
  `05_design_study` and `06_main_results` (scheduled next in the writing order).
- **Binary-response design result** referenced in §04 as established in §design — the
  design-study section must actually present it (next pass).

---

*Pass 1 complete. Next in the approved order: `05_design_study` (the design narrative
that justifies the two protocols and presents the encoding ablation), then
`06_main_results`, then `07_analysis`.*

---

## Pass 2 — Design-space exploration / two-protocol decision (2026-07-13)

**Goal:** rewrite the design study to tell the scientific decision process leading to
the two-protocol methodology, replacing the "T=3, a=28 as universal final config"
narrative.

### Files changed
- `paper_fullpaper/sections/05_design_study.tex` — **full rewrite**.
No other manuscript section modified. No result files touched.

### Main updates (subsection by subsection)
- Added `\label{sec:design}` (previously dangling from the introduction and §04).
- **Intro:** frames the study along four explicit axes — representation quality (Full),
  selection quality (QUBO$-$Random), compression damage (Full$-$QUBO), optimization cost
  (vars/couplers/time) — and states up front that no single config fits all inputs.
- **Response function:** count vs binary; binary is the standard WiSARD readout and is
  dramatically better (EMNIST $0.6907\!\to\!0.9484$, MNIST $0.5840\!\to\!0.9183$) at
  **identical QUBO size** ($R=84$, $3486$ couplers). Explicit disclaimer that this is
  **not bleaching**.
- **Sparse memory + address size:** dense $\mathcal{O}(2^a)$ vs sparse (observed
  addresses only) → enables $a=28$; larger $a$ reduces $R$ and hence QUBO
  variables/couplers; most valuable for image data.
- **Image protocol:** $T$-sweep ($R=28/56/84$); $d_{\mathrm{eff}}=784\times3=2352$,
  $R=\lfloor2352/28\rfloor=\mathbf{84}$, $84$ vars / $3486$ couplers per class. Stated as
  the **final image protocol, not universal**.
- **Tabular collapse:** $16$ features, $T=3\Rightarrow d_{\mathrm{eff}}=48$,
  $a=28\Rightarrow R=\lfloor48/28\rfloor=\mathbf{1}$ → degenerate QUBO; $R\geq10$
  feasibility gate; tabular needs a different configuration.
- **Tabular $T=15\!\to\!T=20$:** feasibility restored ($R=12/27$ then $16/36$); $T=20$
  raises Full ($+0.019$), Random ($+0.029$) and QUBO ($+0.027$) **together**, while the
  QUBO$-$Random gain is essentially unchanged ($+0.022\!\to\!+0.020$) — a
  **representation** gain, not a selection-advantage gain.
- **Encoding ablation (uniform/quantile/Gaussian at fixed $T=20,a=20$):** identical QUBO
  size; mean Full $0.891\!\to\!0.930/0.931$, mean QUBO $0.875\!\to\!0.919/0.921$; Letter
  Full $0.810\!\to\!0.914$. QUBO beats Random $8/9$ under every encoding; the gain is
  *smaller* under the better encodings ($+0.004$ vs $+0.020$). **Gaussian** headline
  (best mean QUBO $0.921$); **quantile** near-equivalent ($0.919$), not overclaimed.
- **Final decision:** two protocols stated explicitly (Image: uniform $T=3$, $a=28$;
  Tabular: Gaussian $T=20$, $a=20$, quantile alternative); reiterates QUBO-WiSARD does
  **not** beat Full — the claim is better-than-Random at fixed RAM budget.

### Tables / figures inserted or referenced
- **New inline table** `tab:response` (binary vs count, image config).
- `\input{tables/encoding_study}` → `tab:encoding_study` (image $T$-sweep) — **defined here**.
- `\input{tables/t15_vs_t20_comparison}` → `tab:tabular-t15-vs-t20` — **defined here**.
- `\input{tables/final_recommended_results}` → `tab:encoding-comparison` (encoding
  ablation, per-dataset means) — **defined here**.
- **Figure** `figures/encoding_ablation/fig1_full_by_encoding.png` (`fig:full_by_encoding`).
- `tab:encoding-ablation` (full 27-cell `encoding_ablation_summary`) is **referenced**
  but intentionally left for an appendix (`% TODO` to `\input` it there) — currently a
  known dangling ref.

### Citations added / TODO(cite)
- Added: `\cite{aleksander1984wisard}` (standard WiSARD response).
- `% TODO(cite)`: WiSARD/DWN references for the $T=3$ image config (replace placeholder
  keys); Gaussian and quantile/distributive thermometer references. No citations invented.

### Remaining inconsistencies
- `tab:encoding-ablation` dangling until the encoding-ablation table is `\input` in an
  appendix (TODO in text).
- `06_main_results` still contains the outdated single-protocol framing, the skeleton
  `tab:main_results` ("…"), and undefined floats `fig:kappa_accuracy`, `fig:ablation`
  (next pass).
- `tables/dataset_plan.tex` and `tables/main_benchmark.tex` still hold the larger TBD /
  un-run dataset list (to reconcile or drop in the results pass).
- Pre-existing missing section labels remain: `sec:method` (03), `sec:results` (06),
  `sec:discussion` (07), `sec:related`, `sec:future`.
- Migrated result tables use `table*` (two-column float); harmless in single-column
  `article` but may be switched to `table` later.

### Next recommended section
`06_main_results` — replace the skeleton with the real multi-dataset results
(`final_protocol_table`, `tabular_summary`, final-decision figures), the QUBO-vs-Random
result at fixed budget, and the accuracy/compression trade-off; reconcile the TBD tables.

*Pass 2 complete.*

---

## Pass 3 — Results section (two-protocol final results) (2026-07-13)

**Goal:** rewrite the results section to present the final results under the correct
two-protocol story; no universal configuration, no un-run datasets, no claim that QUBO
beats Full.

### Files changed
- `paper_fullpaper/sections/06_main_results.tex` — **full rewrite** (replaced the
  skeleton `tab:main_results` and image-only framing).
No other manuscript section modified. No result files touched.

### Results inserted (real values from completed experiments)
- Added `\label{sec:results}` (previously dangling from intro/§04/§05).
- **Framing:** Full = uncompressed upper reference; decisive comparison is QUBO vs
  **Random at the same RAM budget**; gains measure selection quality, **not** capacity;
  classical SA via `dwave-neal`; no quantum advantage.
- **Image (§Image Results):** EMNIST Full $0.9484$, QUBO$_{\kappa=0.8}$ $0.9464$, Random
  $0.9447$, $67/84$ RAMs, $\approx20\%$ reduction, loss $0.0020$; MNIST Full $0.9183$,
  QUBO $0.9150$, loss $0.0033$. Larger QUBO$-$Random advantage at $\kappa=0.6$
  ($+0.0047$ EMNIST, $+0.0130$ MNIST).
- **Tabular (§Tabular Results, Gaussian $T=20$, $a=20$):** QUBO beats Random **8/9**;
  Letter Full $\approx0.914$, QUBO$_{\kappa=0.6}\approx0.878$ vs Random $\approx0.862$
  ($+0.015$, $\approx42\%$ reduction), advantage at every $\kappa$; PenDigits near
  saturation (Full $\approx0.986$, tiny $+$gains); Satimage smaller/noisier, $\kappa=0.9$
  a near-no-headroom case ($-0.0003$, within noise).
- **Encoding ablation (§):** uniform/quantile/Gaussian means (Full $0.891/0.930/0.931$,
  QUBO $0.875/0.919/0.921$, gain $+0.020/+0.004/+0.004$) as an inline summary; better
  encodings raise Full/Random/QUBO together and *shrink* the gap; Gaussian headline,
  quantile near-equivalent (not overclaimed).
- **Trade-off (§):** $\kappa=0.9$ mild / $0.8$ moderate / $0.6$ aggressive; QUBO
  advantage most visible under stronger compression or harder tasks.
- **Cost (§):** image $R=84$/$3486$ couplers; tabular $R=16$/$120$ (Pen, Letter),
  $R=36$/$630$ (Satimage); QUBO solving dominates; tabular $<$ image; SA via
  `dwave-neal`, no quantum execution.

### Tables inserted / skipped
- **Inserted (\input):** `tables/final_protocol_table` (`tab:final-protocol`, headline
  image+tabular) and `tables/encoding_ablation_summary` (`tab:encoding-ablation`, full
  per-cell — this **resolves the dangling ref left by §05**). Referenced (defined in
  §05): `tab:encoding-comparison`, `tab:tabular-t15-vs-t20`, `tab:encoding_study`.
- **Skipped intentionally:** `tables/tabular_summary.tex` — it is the **uniform** $T=20$
  run (`tabular_T20_a20`), not Gaussian, so using it would misattribute the tabular
  results; `tables/main_benchmark.tex` (still TBD); `tables/dataset_plan.tex` (un-run
  datasets).

### Figures inserted / skipped
- **Inserted:** `figures/final_decision/fig1_final_accuracy.png` (`fig:final_accuracy`,
  overview) and `fig2_loss_vs_reduction.png` (`fig:loss_reduction`, trade-off).
- **Referenced as appendix candidates (not inserted):** `fig3_gain_final.png`,
  `figures/encoding_ablation/*`, `figures/final_decision/fig5_cost_final.png`.

### TODOs
- `% TODO(value-check)`: per-$\kappa$ optimization times live in the detailed CSVs;
  image per-$\kappa$ times are estimates (per-seed total / 3). Add a cost table/figure if
  a dedicated cost comparison is wanted.
- Objective-component (redundancy) ablation from the **image** experiments (`paper/`
  exp06) was **removed from the main results** (its figure/table were not migrated into
  `paper_fullpaper`); defer to the discussion or a future migration. *(Per answer #2: keep
  only if cleanly available — it is not yet integrated here.)*
- Citation TODOs unchanged from earlier passes (thermometer/DWN/Gaussian/quantile,
  tabular dataset sources).

### Remaining inconsistencies
- Pre-existing dangling refs still open (to fix when those sections are rewritten):
  `sec:method` (03), `sec:discussion` (07), `sec:related`, `sec:future`,
  `fig:pipeline` (03). **No new dangling ref introduced by §06.**
- `tables/dataset_plan.tex` / `main_benchmark.tex` still hold the TBD / un-run dataset
  list (not referenced by any rewritten section; reconcile or drop later).
- Migrated result tables use `table*` (two-column float); harmless in single-column
  `article`.

### Quality checks (all pass)
1. No outdated universal-protocol or forbidden claims. 2. Only the 5 completed datasets
reported. 3. No un-run dataset as a result. 4. QUBO never claimed to beat Full. 5. All
`\input` tables exist, none duplicated (`tab:encoding-ablation` defined once). 6. All
`\includegraphics` files exist. 7. Labels unique. 8. No new unresolved refs (several
resolved). 9. No invented citations.

### Next recommended section
`07_analysis` — add the representation-vs-selection mechanism (insert
`figures/final_decision/fig6_representation_vs_selection.png`) and the fixed-cost
encoding-quality result; keep the quantum/limitations discussion. Then `03_qubo_wisard`
(light edit + method figures), `01`/`00`, `10`, `related_works`, appendices.

*Pass 3 complete.*

---

## Pass 4 — Discussion / analysis (mechanism + implications) (2026-07-13)

**Goal:** rewrite the discussion to interpret the results under the two-protocol story —
mechanisms and implications, not a restatement of the results.

### Files changed
- `paper_fullpaper/sections/07_analysis.tex` — **full rewrite** into the seven requested
  subsections.
No other manuscript section modified. No result files touched.

### Main analysis updates
- Added `\label{sec:discussion}` and `\label{sec:future}` — **fixes two pre-existing
  dangling refs** (both referenced from §04 and elsewhere).
- **§1 Structural selection vs representation quality:** the four-axis framing
  (representation = Full; selection = QUBO$-$Random; compression damage = Full$-$QUBO;
  cost = vars/couplers/time); explicit statement that a better encoding raises Full,
  Random and QUBO together, so a *smaller* QUBO$-$Random gap does **not** mean the
  formulation got worse. Anchored by the representation-vs-selection figure.
- **§2 Why better encodings shrink the gap:** two evidence lines — $T=15\!\to\!T=20$
  ($\Delta$Full $+0.019$, $\Delta$Random $+0.029$, $\Delta$QUBO $+0.027$; gain
  $+0.022\!\to\!+0.020$) and uniform$\to$Gaussian/quantile (Full $0.891\!\to\!0.931$,
  QUBO $0.875\!\to\!0.921$; gain $+0.020\!\to\!+0.004$). Headroom (Full$-$Random) shrinks
  as Random rises; the larger gain under weaker encodings is because Random suffers more,
  not because the QUBO is better. Explicit: the gap is the wrong axis for choosing an
  encoding; Gaussian headline (best mean QUBO $0.921$), quantile near-equivalent
  ($0.919$), difference small — **not overclaimed**.
- **§3 When QUBO-WiSARD is most useful:** aggressive $\kappa$, hard tasks, enough RAMs,
  non-saturated representation; Letter (clearest), PenDigits (saturated), Satimage
  $\kappa=0.9$ (no headroom), image $\kappa=0.8$ (strong model).
- **§4 Domain-specific WiSARD design:** image $T=3,a=28\Rightarrow R=84$; tabular
  collapse $R=1$; need $T=20,a=20$ + adaptive placement. QUBO general; representation
  domain-specific.
- **§5 Optimization complexity / hardware:** variables are RAMs not features; couplers
  $R(R-1)/2$; sparse memory enables large $a$; architecture controls QUBO size pre-solve.
  Ising/QUBO-compatible; classical SA only; **no quantum advantage**; small $R=16$
  tabular QUBOs as first PoC for annealing/QAOA; image $R=84$ as a harder benchmark.
- **§6 Limitations** and **§7 Future work** (see below).

### Figures inserted / skipped
- **Inserted:** `figures/final_decision/fig6_representation_vs_selection.png`
  (`fig:repr_vs_selection`) — the single conceptual synthesis figure.
- **Skipped (mentioned as candidates, not inserted):**
  `figures/final_decision/fig5_cost_final.png`, `figures/encoding_ablation/*`.

### Limitations added
$n=5$ small-sample statistics (cautious, min two-sided $p=0.0625$); classical SA only;
fixed $\alpha,\beta,\lambda$; per-class independent optimization; only 5 datasets; no
non-QUBO pruning/feature-selection baseline yet; no physical quantum hardware; Gaussian
vs quantile difference small and not to be over-interpreted.

### Future work added
More datasets; non-QUBO pruning/feature-selection baselines; coefficient sensitivity;
alternative utility/redundancy measures; joint multi-class QUBO; hardware execution
(D-Wave / QAOA); generalization to other WNNs and structural-selection problems.

### Citations added / TODO(cite)
- Added (all resolve in `references.bib`, none invented): `lucas2014ising`,
  `glover2019tutorial`, `johnson2011quantum`, `mcgeoch2020dwave`, `farhi2014qaoa`,
  `han2015deep`, `li2017pruning`, `frankle2019lottery`.
- `% TODO`: the redundancy-component (objective) ablation exists only for the image
  experiments (`paper/` exp06) and is not yet migrated; when migrated it can substantiate
  the redundancy term's role directly.

### Remaining inconsistencies
- Pre-existing dangling refs now down to three: `sec:method` (03), `sec:related`
  (related_works), `fig:pipeline` (03) — to resolve when those sections are rewritten.
  **No new dangling ref introduced by §07.**
- `tables/dataset_plan.tex` / `main_benchmark.tex` still hold the TBD / un-run list
  (unreferenced; reconcile or drop later).

### Quality checks (all pass)
1. Does not restate results tables (interpretive numbers only). 2. Interprets
representation vs selection quality. 3. No QUBO-beats-Full claim. 4. No quantum advantage
(only the negated disclaimer). 5. Gaussian vs quantile treated cautiously. 6. Inserted
figure exists. 7. Labels unique. 8. No new unresolved refs (two resolved). 9. No invented
citations.

### Next recommended section
`03_qubo_wisard` — light edit to remove the single-config lock-in at its end and insert
the method figures (`structural/fig_qubo_interaction_graph`, `structural/fig_ising_graph`);
add `\label{sec:method}` to resolve the remaining cross-ref. Then `01`/`00`, `10`,
`related_works` (+ `sec:related`, `fig:pipeline`), and the appendices.

*Pass 4 complete.*

---

## Pass 5 — Proposed Method: light edit for encoding-agnosticism (2026-07-13)

**Goal:** targeted (non-rewrite) edits to `03_qubo_wisard.tex` — add the section label,
make the method clearly encoding-agnostic, reinforce the post-training framing, correct
the QUBO-size numbers, and resolve the dangling pipeline figure.

### Files changed
- `paper_fullpaper/sections/03_qubo_wisard.tex` — **surgical edits** (formulation, math,
  and prose otherwise preserved).
No other manuscript section modified. No result files touched.

### Main updates
- **`\label{sec:method}` added** — resolves the dangling ref from §01/§04/§05/§06/§07.
- **Post-training / encoding-agnostic reinforcement:** new paragraph after the opening —
  QUBO-WiSARD does not retrain WiSARD, does not modify RAM contents, is **not** intended
  to outperform Full (Full is the uncompressed reference), and the meaningful comparison
  is QUBO vs Random at the same RAM budget; the formulation is independent of encoding and
  address size (protocols deferred to §design).
- **`fig:pipeline` resolved:** the "summarizes the complete workflow" sentence now points
  to `Algorithm~\ref{alg:qubo_wisard}` (which already lists the workflow) — the dangling
  figure reference is removed, no figure invented.
- **QUBO-size claim corrected (was wrong):** the old text stated $T=3,a=28$ gives
  "$28$ RAM nodes... $28$ variables and $378$ couplings" (that is the $T=1$ case) and
  framed it as a universal "favorable compromise." Replaced with encoding-agnostic,
  per-protocol numbers: image $T=3,a=28\Rightarrow d_{\mathrm{eff}}=2352$, $R=84$, $3486$
  couplers (with $T=1,a=28\Rightarrow R=28$, $378$ as the contrast); tabular
  $T=20,a=20\Rightarrow R=16$/$120$ (Pen, Letter) and $R=36$/$630$ (Satimage).
- **$k$ made consistent with the algorithm/implementation:** Eq.~(kappa) changed from
  $k=\kappa R$ to $k=\max(1,\lfloor\kappa R\rfloor)$, with the rounding/lower-bound rule
  explained (matches Alg.~\ref{alg:qubo_wisard}).
- **Class-wise independence clarified:** the $N_{\mathrm{QUBO}}=CR$ note now states these
  are $C$ separate $R$-variable QUBOs solved independently, explicitly **not** a single
  joint $CR$-variable problem.
- **Terminology:** "conventional... pruning" → "weight pruning" (describing *other*
  methods only); "trainable parameters" → "learned weights"/"numerical parameters" (the
  discouraged term removed while keeping the correct "weightless" contrast). Variables are
  reaffirmed as RAM nodes, not features/pixels/bits/addresses.

### Figures inserted / skipped
- **Inserted:** `figures/structural/fig_qubo_interaction_graph.pdf` (`fig:qubo_graph`, in
  the QUBO-formulation subsection) and `figures/structural/fig_ising_graph.pdf`
  (`fig:ising_graph`, in the quantum-scalability subsection, with an explicit "no quantum
  advantage" caption). Both files verified present.
- **Skipped:** no pipeline diagram exists — not invented (resolved via the Algorithm ref).

### References fixed / added
- Added `\cite{farhi2014qaoa}` (QAOA) — resolves in `references.bib`. No citations
  invented. Existing citation TODOs unchanged.

### TODOs
- None newly introduced in §03. Prior citation TODOs (thermometer/DWN/Gaussian/quantile,
  tabular dataset sources) remain in §02/§04/§05.

### Remaining inconsistencies
- **Only one dangling ref remains in the whole document: `sec:related`** (the
  related-work stub) — to be fixed when `related_works.tex` is written. `fig:pipeline` and
  `sec:method` are now resolved.
- `tables/dataset_plan.tex` / `main_benchmark.tex` still hold the TBD / un-run list
  (unreferenced by any rewritten section; reconcile or drop later).

### Quality checks (all pass)
1. `\label{sec:method}` present. 2. `fig:pipeline` removed (→ Algorithm ref). 3. No
universal $T=3,a=28$ claim. 4. No wrong $R=28$ for image $T=3,a=28$ (correct $R=84$;
$R=28$ only as the $T=1$ contrast). 5. QUBO variables are RAM nodes. 6. Current
experiments described as class-wise independent QUBOs. 7. No QUBO-beats-Full claim
(only the negated statement). 8. Inserted figures exist. 9. Labels unique. 10. No
invented citations.

### Next recommended section
`related_works.tex` (currently the stub "Refs Refs Refs") — write the related-work
section and add `\label{sec:related}` to clear the last dangling ref; then `01`/`00`
(align contributions/abstract), `10_conclusion`, and the three appendices (fill from
`experiments/`).

*Pass 5 complete.*

---

## Pass 6 — Related Work section (2026-07-13)

**Goal:** replace the `Refs Refs Refs` stub with a real Related Work section, add
`\label{sec:related}` (the last dangling ref), and position QUBO-WiSARD precisely
without overclaiming novelty.

### Files changed
- `paper_fullpaper/sections/related_works.tex` — **written from stub to full section**.
No other manuscript section modified. No result files touched.

### Subsections written (6)
1. Weightless Neural Networks and WiSARD.
2. Input Encoding and WiSARD Variants.
3. Model Compression and Structural Selection.
4. QUBO and Ising Optimization in Machine Learning.
5. Quantum and Quantum-Inspired Optimization.
6. Positioning of the Present Work (precise, non-overclaimed novelty; explicit contrast
   with quantum-WNN "learning" reformulations vs. this paper's classical WiSARD +
   post-training RAM selection).

### Framing / novelty (as required)
- Opens by stating QUBO-WiSARD is not the first WNN/WiSARD/QUBO/quantum-inspired work;
  the contribution is specifically post-training RAM-node selection as a QUBO, with the
  five itemized contributions restated in the positioning subsection.
- Terminology respected: WNN = broader family; WiSARD = a specific RAM-node WNN
  architecture; **RAM-node structural selection** (not feature selection); **post-training
  structural compression** (not weight pruning — pruning is scoped to *other*, weighted
  models).

### Citations used (23, all real, none invented)
`aleksander1984wisard`, `aleksander1990neural`, `deGregorio2018experimental`,
`lima2019wisardpkg`, `susskind2021wispike`, `han2015deep`, `li2017pruning`,
`frankle2019lottery`, `lucas2014ising`, `glover2019tutorial`, `neven2008binary`,
`benedetti2017quantum`, `adachi2015dnn`, `kirkpatrick1983sa`, `neal2019`,
`kadowaki1998quantum`, `johnson2011quantum`, `martonak2002sqa`, `farhi2014qaoa`,
`biamonte2017qml`, `cerezo2021vqa`, `mcgeoch2020dwave`, `openjij2022`.
- The **placeholder keys** `WISARD`, `DASILVA201252`, `BTHOWeN`, `PRUNING` were
  deliberately **not** cited (they would render as "Placeholder reference"); their real
  equivalents were used instead.

### TODO(cite) markers left (5)
- Thermometer/unary encoding origin + WiSARD encoding/address/response sensitivity.
- Dynamic WiSARD Network (DWN) / Bloom WiSARD / **BTHOWeN** (only a placeholder key
  exists).
- Representative quantization and knowledge-distillation compression references.
- ML-specific QUBO/Ising **feature-selection** reference.
- **Quantum WNN paper** (e.g.\ "Classical and superposed learning for quantum weightless
  neural networks") — no matching bib entry; not invented.

### Missing references (for the authors to supply)
The five TODO(cite) items above — in particular a real BTHOWeN/DWN citation (to replace
the placeholder key) and the quantum-WNN paper referenced in the positioning contrast.

### Remaining inconsistencies
- **Zero dangling references remain in the entire document** (`sec:related` was the last;
  `fig:pipeline` and `sec:method` were resolved in Pass 5). All `\cite` keys resolve; no
  duplicate labels.
- `tables/dataset_plan.tex` / `main_benchmark.tex` still hold the TBD / un-run dataset
  list (unreferenced by any section; reconcile or drop later).
- Placeholder bib entries (`WISARD`, `DASILVA201252`, `BTHOWeN`, `PRUNING`) remain in
  `references.bib` (and `references_overleaf_original.bib`) but are now uncited; they can
  be replaced with real entries when the TODO(cite) sources are supplied.

### Quality checks (all pass)
`\label{sec:related}` present; no `Refs Refs Refs`; all `\cite` keys resolve; no invented
citations; no placeholder keys cited; no quantum-advantage claim (only the negated
disclaimer); WiSARD described as a specific WNN architecture; novelty precise and not
overstated; no un-run experimental claims; the last dangling ref (`sec:related`)
resolved.

### Next recommended section
`01_introduction` + `00_abstract` — align the contributions list and abstract with the
settled two-protocol results and the representation-vs-selection framing; then
`10_conclusion`, and fill the three appendices (`a_dataset_details`,
`b_complete_results`, `c_reproducibility`) from `experiments/`. Optionally reconcile or
drop `tables/dataset_plan.tex` and `main_benchmark.tex`.

*Pass 6 complete.*

---

## Pass 7 — Introduction and Abstract alignment (2026-07-13)

**Goal:** align `01_introduction.tex` and `00_abstract.tex` with the settled two-protocol
/ representation-vs-selection story.

### Files changed
- `paper_fullpaper/sections/01_introduction.tex` — design-space paragraph onward
  rewritten (opening context paragraphs preserved); one word reworded (see below).
- `paper_fullpaper/sections/00_abstract.tex` — **full rewrite**.
- `paper_fullpaper/sections/02_background.tex` — **one necessary line added**:
  `\label{sec:background}` (so the introduction's organization paragraph can reference it
  without a dangling ref). No other change to §02.
No result files touched.

### Introduction updates
- Kept the WNN/WiSARD context, redundancy/problem, combinatorial and QUBO-motivation
  paragraphs (already aligned).
- Added the **method-in-brief** (train → freeze → estimate utility/redundancy on
  validation → solve one class-wise QUBO → apply RAM mask) and the **empirical framing**:
  post-training structural compression; Full is the uncompressed upper reference (not a
  competitor); the decisive baseline is **Random at the same RAM budget**; explicit
  **representation-quality vs selection-quality** distinction.
- Added the **two-protocol** result (image: uniform $T=3$, $a=28$; tabular: Gaussian
  $T=20$, $a=20$; quantile as near-equivalent) and the **main findings** (image: near-Full
  under $\approx20\%$ RAM reduction; tabular: beats Random in 8/9; better encodings raise
  Full/Random/QUBO together, shrinking the gap).
- Replaced the run-on contributions sentence with a **6-item itemized list** (QUBO
  formulation; utility/redundancy/cardinality objective; sparse memory; design-space
  study; two-protocol evaluation; hardware-aware analysis with explicit "no quantum
  advantage"). Softened "consistently outperforms random" to the fixed-budget,
  large-majority framing.
- Updated the **organization paragraph** to match the current structure (Related work,
  Background, Method, Experimental methodology, Design study, Results, Discussion,
  Conclusion) — now referencing `sec:background`.
- Reworded a preserved prior-work phrase "introducing bleaching strategies" →
  "adjusting the discriminator response function" to comply with the no-"bleaching" rule
  (the term now appears nowhere in intro/abstract).

### Abstract updates
Full rewrite: WiSARD/WNN context; post-training RAM-node selection; QUBO with
utility/redundancy/cardinality; sparse memory enabling large $a$; the two protocols
(image $T=3,a=28$; tabular Gaussian $T=20,a=20$, quantile near-equivalent); Full as
reference and Random at fixed budget as the comparison; key results ($\approx20\%$ image
RAM reduction near-Full; 8/9 tabular); representation-vs-selection; classical simulated
annealing; QUBO/Ising-compatible with **no quantum-advantage claim**. Kept to two headline
numbers.

### Citations added / TODOs
- No new citations added in the introduction or abstract (kept citation-light; none
  removed, none invented). No new TODO markers introduced.

### Remaining inconsistencies
- **Document-wide: zero dangling references, zero unresolved/invented citations, no
  duplicate labels** (verified after this pass).
- `tables/dataset_plan.tex` / `main_benchmark.tex` still hold the TBD / un-run dataset
  list (unreferenced by any section; reconcile or drop later).
- Placeholder bib entries (`WISARD`, `DASILVA201252`, `BTHOWeN`, `PRUNING`) remain in
  `references.bib` but are uncited; replace when TODO(cite) sources are supplied.

### Quality checks (all pass)
1. Abstract and intro both mention two protocols. 2. Neither claims QUBO beats Full.
3. Neither claims quantum advantage (only the negated disclaimer). 4. No universal
$T=3,a=28$ claim (explicitly negated). 5. Contributions match completed work (6 items).
6. Only the five completed datasets named. 7. All section refs resolve
(`sec:background` added). 8. All citations resolve. 9. No new TODOs introduced. 10. No
invented citations.

### Next recommended section
`10_conclusion` — mirror the settled two-protocol / representation-vs-selection story and
the "structural compression, not accuracy improvement" framing; then fill the three
appendices (`a_dataset_details`, `b_complete_results`, `c_reproducibility`) from
`experiments/`, and finally reconcile or drop `tables/dataset_plan.tex` and
`main_benchmark.tex`.

*Pass 7 complete.*

---

## Pass 8 — Conclusion (2026-07-13)

**Goal:** rewrite the conclusion to mirror the settled two-protocol / representation-vs-
selection story, introducing no new claims or numbers.

### Files changed
- `paper_fullpaper/sections/10_conclusion.tex` — **full rewrite** (5 synthetic paragraphs).
No other manuscript section modified. No result files touched.

### Conclusion updates
- **What was proposed:** QUBO-WiSARD as post-training structural compression; RAM-node
  selection as a class-wise QUBO with utility + redundancy + cardinality; one QUBO per
  discriminator.
- **What it does not do:** does not retrain WiSARD, does not modify stored RAM contents,
  does not aim to beat Full (Full = uncompressed upper reference); decisive comparison is
  QUBO vs Random at the same RAM budget.
- **Design-study learnings:** binary response improves accuracy at unchanged QUBO size;
  sparse memory enables large $a$; no single configuration suits all inputs; $T=3,a=28$
  fits image but collapses on tabular (one RAM/class); tabular needs higher resolution +
  data-adaptive placement; Gaussian $T=20,a=20$ headline, quantile near-equivalent.
- **Empirical findings:** image near-Full under $\approx20\%$ RAM reduction; tabular beats
  Random in 8/9; better encodings raise Full/Random/QUBO together, so representation vs
  selection are distinct axes.
- **Optimization/hardware:** variables are RAM nodes (not pixels/features/weights);
  $R=\lfloor d_{\mathrm{eff}}/a\rfloor$ controls QUBO size, couplers $R(R-1)/2$; sparse
  memory + address size give compact instances; classical SA; QUBO/Ising-compatible with
  **no quantum-advantage claim**.
- **Limitations/future work (concise):** more datasets; non-QUBO pruning/selection
  baselines; $\alpha,\beta,\lambda$ sensitivity; alternative utility/redundancy; joint
  multi-class QUBO; physical quantum annealing / QAOA-style studies; extension to other
  WNNs / structural-selection problems.
- Only two numbers used (both already in the results section): $\approx20\%$ RAM reduction
  ("one fifth") and 8/9 tabular ("eight of the nine"). No new results introduced.

### Remaining TODOs
- None newly introduced in the conclusion (no citations added; none needed). Prior
  citation TODOs remain in §02/§04/§05/related work.

### Remaining inconsistencies
- **Document-wide: zero dangling references, zero unresolved/invented citations, no
  duplicate labels** (re-verified after this pass).
- `tables/dataset_plan.tex` / `main_benchmark.tex` still hold the TBD / un-run dataset
  list (unreferenced by any section; reconcile or drop).
- Placeholder bib entries (`WISARD`, `DASILVA201252`, `BTHOWeN`, `PRUNING`) remain but are
  uncited; replace when TODO(cite) sources are supplied.

### Quality checks (all pass)
1. No new results introduced (only $\approx20\%$ and 8/9). 2. No QUBO-beats-Full claim
(only the negation). 3. No quantum-advantage claim (only the negation). 4. Two protocols
mentioned correctly. 5. Representation vs selection distinguished. 6. Gaussian vs quantile
cautious (near-equivalent). 7. Only the five completed datasets named. 8. No invented
citations (none added). 9. No new unresolved refs or labels; document still has zero
dangling refs.

### Next recommended step
Fill the three appendices from `experiments/`: `a_dataset_details` (dataset dimensions,
splits, $d_{\mathrm{eff}}$, $R$, QUBO size), `b_complete_results` (per-dataset/seed/$\kappa$
tables), `c_reproducibility` (seeds, splits, preprocessing, $\alpha,\beta,\lambda$, solver
settings, output paths). Then reconcile or drop `tables/dataset_plan.tex` and
`tables/main_benchmark.tex`, and (optionally) replace the placeholder bib entries once the
TODO(cite) sources are available.

*Pass 8 complete.*

---

## Pass 9 — Appendices filled (2026-07-13)

**Goal:** fill the three appendix stubs with factual, traceable values from the completed
experiments (no citations, no invented values).

### Files changed
- `paper_fullpaper/appendices/a_dataset_details.tex` — filled.
- `paper_fullpaper/appendices/b_complete_results.tex` — filled.
- `paper_fullpaper/appendices/c_reproducibility.tex` — filled.
No main sections modified. No result files touched. No citations/bibliography edits.

### Appendix contents added
- **A — Dataset Details** (`app:datasets`): two tables of traceable values for the five
  completed datasets only (unrun datasets explicitly excluded). Table
  `tab:app-dataset-char` (domain, samples, features, classes, train/val/test) and Table
  `tab:app-dataset-struct` (encoding, $T$, $a$, $d_{\mathrm{eff}}$, $R$=vars, couplers).
  Values verified from the ablation/T20 `meta.json` and the image-sweep config: image
  $R=84$/$3486$; PenDigits/Letter $R=16$/$120$; Satimage $R=36$/$630$; tabular splits
  6595/1649/2748, 12000/3000/5000, 3857/965/1608; image 16000/4000/5000.
- **B — Complete Results** (`app:results`): references the primary tables already in the
  main text (`tab:final-protocol`, `tab:encoding-comparison`, `tab:encoding-ablation`,
  `tab:encoding_study`, `tab:tabular-t15-vs-t20`) to avoid duplicate labels, and
  `\input{tables/tabular_summary}` (the previously-unused **uniform** $T=20$ tabular
  results, `tab:tabular-t20-a20`) as a completeness/baseline table, clearly labelled as the
  uniform encoding.
- **C — Reproducibility Checklist** (`app:repro`): datasets; seeds $\{1..5\}$; split
  strategy (tabular 25\%/20\% stratified seed 42; image 20k/5k subset, val 0.2); the three
  thermometer encodings (train-fit definitions); the two protocols; sparse backend; binary
  response; QUBO coefficients $\alpha{=}3.0,\beta{=}0.2,\lambda{=}1.5$; $\kappa\in\{0.6,0.8,
  0.9\}$, $k=\max(1,\lfloor\kappa R\rfloor)$; solver = classical SA via \texttt{dwave-neal},
  $500{\times}2000$; output-folder locations under \texttt{experiments/}; and the known
  caveats ($n=5$; image per-$\kappa$ times estimated; no physical quantum hardware; no
  non-QUBO baseline yet).

### Tables inserted
- `\input{tables/tabular_summary}` (`tab:tabular-t20-a20`, uniform $T=20$) — Appendix B.
  All other result tables referenced by `\ref` (already `\input` in §05/§06); nothing
  duplicated.

### TODO(value/source/format) markers left (3)
- `a_dataset_details.tex`: `TODO(source)` — optional dataset provenance IDs (OpenML/UCI).
- `b_complete_results.tex`: `TODO(value)` — a per-seed appendix table is not migrated as a
  `.tex`; can be generated from the detailed CSVs if desired.
- `c_reproducibility.tex`: `TODO(source)` — optional code commit hash / dependency versions.
No `TODO(format)` needed (appendix tables fit; migrated `tabular_summary` uses `table*`,
harmless in single-column `article`).

### Remaining inconsistencies
- `tables/dataset_plan.tex` and `tables/main_benchmark.tex` remain TBD and unreferenced
  (Appendix A supersedes `dataset_plan`; the main results supersede `main_benchmark`) —
  reconcile/drop next.
- Document-wide: **zero dangling refs, zero duplicate labels, no invented citations**
  (re-verified after this pass).

### Quality checks (all pass)
1. Only appendix files + this log changed. 2. No result files changed. 3. All `\input`
tables exist. 4. No unrun datasets reported as results. 5. No invented values (all traceable;
gaps marked TODO). 6. Missing values marked `TODO(value)`/`TODO(source)`. 7. LaTeX
environments balanced. 8. No new unresolved refs or duplicate labels.

### Next recommended step
Reconcile or drop `tables/dataset_plan.tex` and `tables/main_benchmark.tex` (now redundant
with Appendix A and the main results); then a first end-to-end **Overleaf compile** and a
global consistency audit of the full draft. Citations remain deferred (manual).

*Pass 9 complete.*

---

## Pass 10 — Archive obsolete TBD tables (2026-07-13)

**Goal:** remove the two obsolete TBD/unrun-dataset tables from the active `tables/`
directory so they cannot be accidentally used, without deleting them.

### Files moved (not deleted)
- `paper_fullpaper/tables/dataset_plan.tex`
  → `paper_fullpaper/tables/archive_obsolete/dataset_plan_OBSOLETE_TBD_UNRUN_DATASETS.tex`
- `paper_fullpaper/tables/main_benchmark.tex`
  → `paper_fullpaper/tables/archive_obsolete/main_benchmark_OBSOLETE_TBD.tex`
- New: `paper_fullpaper/tables/archive_obsolete/README.md` (explains the archive).

No manuscript section, result file, or bibliography was modified. Content of the two
tables is unchanged (preserved for provenance).

### Archive path
`paper_fullpaper/tables/archive_obsolete/`

### Reason for archiving
Both were early-blueprint tables: `dataset_plan` lists **unrun datasets** (Iris, Wine,
Breast Cancer, Optical Digits, Segment, Vehicle, Shuttle) with `TBD` values; `main_benchmark`
is an all-`TBD` template that assumes a single `T=3,a=28` config for every dataset
(superseded by the two-protocol methodology). Both were **unreferenced** (no `\input`, no
`\ref` to `tab:dataset_plan`/`tab:main_benchmark`) and are superseded by Appendix A
(`app:datasets`) and the real result tables in §05/§06 and Appendix B.

### Verification
- No `\input`/`\ref` to the old filenames or labels anywhere in the manuscript (outside the
  archive folder).
- Document-wide: **zero dangling refs, zero duplicate labels**; the labels
  `tab:dataset_plan`/`tab:main_benchmark` no longer appear in the compiled document.
- No unrun datasets present in any section or appendix body (they now exist only inside the
  archived files).
- No tracked files changed; `experiments/` and `results/` untouched.

### Remaining cleanup items
- The `tables/` directory now contains only real, used result tables plus
  `archive_obsolete/`.
- Placeholder bib entries (`WISARD`, `DASILVA201252`, `BTHOWeN`, `PRUNING`) remain in
  `references.bib` but are uncited (citations deferred, out of scope).
- TODO(value/source) markers in the appendices remain (per-seed table, dataset IDs, commit
  hash) — optional, non-blocking.

### Next recommended step
First end-to-end **Overleaf compile** of `paper_fullpaper/main.tex` (no local LaTeX
toolchain here): verify float placement, `table*` widths, and figure rendering; then a
global consistency audit of the full prose draft. Citations remain deferred (manual).

*Pass 10 complete.*
