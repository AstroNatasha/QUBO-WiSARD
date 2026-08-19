#!/usr/bin/env bash
# Consolidated status of the in-flight experiments and manuscript changes.
# Usage: bash status.sh            (snapshot)
#        watch -n 30 bash status.sh  (live)
cd "$(dirname "$0")" || exit 1
BOLD=$'\033[1m'; DIM=$'\033[2m'; GRN=$'\033[32m'; YEL=$'\033[33m'; RST=$'\033[0m'

echo "${BOLD}== JOBS EM EXECUCAO ==${RST}"
running=0
# Match only real interpreter processes from this project's venv, otherwise the
# shell that invoked this script (whose command line may mention the scripts by
# name) is reported as a running job.
ACTIVE=$(ps -eo cmd | grep "\.venv/bin/python" | grep -v grep)
for pat in run_ablation.py run_rf_pruning.py run_cost_metrics.py run_knapsack.py; do
  if echo "$ACTIVE" | grep -q "$pat"; then
    echo "  ${YEL}rodando${RST}  $pat"; running=1
  fi
done
if pgrep -f "bash .*run_remaining.sh" >/dev/null 2>&1; then
  echo "  ${YEL}ativo${RST}    run_remaining.sh (orquestrador)"; running=1
fi
[ $running -eq 0 ] && echo "  ${DIM}nenhum${RST}"

echo
echo "${BOLD}== PROGRESSO DA ABLACAO 30 SEEDS ==${RST}"
P=experiments/tabular_encoding_ablation_T20_a20_seeds30/progress.json
if [ -f "$P" ]; then
  python3 - "$P" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
done,tot,el=d["done"],d["total"],d["elapsed_s"]
eta=el/max(done,1)*(tot-done)/60
bar=int(30*done/tot)
print(f"  [{'#'*bar}{'.'*(30-bar)}] {done}/{tot} ({d['pct']:.1f}%)")
print(f"  decorrido {el/60:.0f} min | ETA {eta:.0f} min")
PY
else
  echo "  ${DIM}ainda nao iniciado${RST}"
fi

echo
echo "${BOLD}== RESULTADOS JA GRAVADOS ==${RST}"
for f in \
  experiments/tabular_encoding_ablation_T20_a20_seeds30/encoding_ablation_summary.csv \
  experiments/tabular_encoding_ablation_T20_a20_seeds30/statistical_analysis.md \
  experiments/generalization_rf/rf_summary.csv \
  experiments/cost_metrics/cost_summary.csv \
  experiments/memory_knapsack/knapsack_summary.csv ; do
  if [ -f "$f" ]; then echo "  ${GRN}pronto${RST}   $f"; else echo "  ${DIM}pendente${RST} $f"; fi
done

echo
echo "${BOLD}== CODIGO NOVO (experimentos) ==${RST}"
for f in experiments/memory_knapsack/knapsack_qubo.py \
         experiments/memory_knapsack/run_knapsack.py \
         experiments/cost_metrics/run_cost_metrics.py \
         experiments/generalization_rf/run_rf_pruning.py ; do
  [ -f "$f" ] && printf "  %-52s %4s linhas\n" "$f" "$(grep -c '' "$f")"
done

echo
echo "${BOLD}== MANUSCRITO: O QUE MUDEI ==${RST}"
for f in paper_neurocomputing/sections/08_cost.tex \
         paper_neurocomputing/sections/09_generality.tex \
         paper_neurocomputing/tables/optimization_cost.tex ; do
  [ -f "$f" ] && printf "  ${GRN}novo${RST}      %-48s %4s palavras\n" "$f" "$(wc -w < "$f")"
done
echo "  ${GRN}editado${RST}   paper_neurocomputing/sections/07_analysis.tex  (+ subsecao da mochila)"
echo "  ${GRN}editado${RST}   paper_neurocomputing/sections/related_works.tex (+ citacao da Silva)"
echo "  ${GRN}editado${RST}   paper_neurocomputing/references.bib             (DASILVA201252 corrigido)"
echo "  ${GRN}editado${RST}   paper_neurocomputing/main.tex                   (+ secoes 08, 09)"
echo "  ${DIM}intacto${RST}   00_abstract / 06_main_results / 10_conclusion  (aguardam as 30 seeds)"

echo
echo "${BOLD}== LOGS AO VIVO ==${RST}"
echo "  tail -f experiments/tabular_encoding_ablation_T20_a20_seeds30/run30.log"
echo "  tail -f experiments/generalization_rf/rf_run.log"
echo "  tail -f pipeline.log   ${DIM}<- orquestrador${RST}"
