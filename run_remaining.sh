#!/usr/bin/env bash
# Runs everything still pending, unattended. Safe to disconnect: no network needed
# (datasets are already cached) and each stage writes its results to disk before the
# next begins. Progress goes to pipeline.log; check with: bash status.sh
cd "$(dirname "$0")" || exit 1
PY=.venv/bin/python
LOG=pipeline.log
say(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "=== pipeline iniciado ==="

# 1. Wait for the 30-seed ablation already in flight.
if pgrep -f "python.*run_ablation.py" >/dev/null; then
  say "aguardando ablacao 30 seeds..."
  while pgrep -f "python.*run_ablation.py" >/dev/null; do sleep 20; done
fi
say "ablacao 30 seeds concluida"

# 2. Statistical analysis at n=30.
cd experiments/tabular_encoding_ablation_T20_a20_seeds30 2>/dev/null && {
  say "analise estatistica n=30..."
  ../../$PY analyze_ablation.py >> "../../$LOG" 2>&1 && say "  ok" || say "  FALHOU"
  cd ../..
}

# 3. The decisive test: does the QUBO beat greedy top-k on WiSARD?
#    Run on the uniform encoding too, where the headroom is largest and the test
#    therefore has the most power to separate the two.
say "teste top-k (gaussiano)..."
$PY experiments/cost_metrics/run_cost_metrics.py >> "$LOG" 2>&1 && say "  ok" || say "  FALHOU"

say "teste top-k (uniforme, maior folga)..."
sed -i 's/^T, ADDRESS_SIZE, ENCODING = 20, 20, "gaussian"/T, ADDRESS_SIZE, ENCODING = 20, 20, "uniform"/' \
  experiments/cost_metrics/run_cost_metrics.py
$PY - <<'PYEOF' >> "$LOG" 2>&1
import sys; sys.path.insert(0,'experiments/cost_metrics')
from pathlib import Path
from run_cost_metrics import main, DATASETS
df, g = main(DATASETS) if False else (None, None)
import run_cost_metrics as m
rows=[]
for ds in m.DATASETS: rows += m.run_dataset(ds)
df,g = m.summarize(rows)
out=Path('experiments/cost_metrics')
df.to_csv(out/'cost_detailed_uniform.csv', index=False)
g.to_csv(out/'cost_summary_uniform.csv', index=False)
print(g.to_string(index=False))
PYEOF
sed -i 's/^T, ADDRESS_SIZE, ENCODING = 20, 20, "uniform"/T, ADDRESS_SIZE, ENCODING = 20, 20, "gaussian"/' \
  experiments/cost_metrics/run_cost_metrics.py
say "  ok"

# 4. Knapsack constraint at 5 seeds, for the negative-result subsection.
say "mochila 5 seeds..."
$PY experiments/memory_knapsack/run_knapsack.py >> "$LOG" 2>&1 && say "  ok" || say "  FALHOU"

say "=== pipeline concluido ==="
say "resultados em: experiments/{tabular_encoding_ablation_T20_a20_seeds30,cost_metrics,memory_knapsack,generalization_rf}"
