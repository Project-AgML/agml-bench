#!/bin/bash
# Rebuild the paper's statistics, tables, figures 4-7 and numbers from run outputs, then compare with the paper's values.
#
# usage (from the repo root):
#   bash research/scripts/paper/reproduce.sh
#   AGML_BENCH_SEEDS=... AGML_BENCH_EXP24=... AGML_BENCH_BASELINES=... AGML_BENCH_YOLO=... bash research/scripts/paper/reproduce.sh
#
# Inputs (defaults are the out dirs of research/experiments/*.plan and research/README.md):
#   AGML_BENCH_SEEDS      Experiment 1 runs, one subdir per seed (s0, s1, s2)        default runs/exp/seeds
#   AGML_BENCH_EXP24      Experiments 2-4 runs (order/, nota/, noidk/) and nothing else  default runs/exp24
#   AGML_BENCH_BASELINES  chance baselines (chance/s*/)                             default runs/baselines
#   AGML_BENCH_YOLO       YOLO11 runs (<shots>shot/s<subset>/)                      default runs/yolo11s-shared
#   AGML_BENCH_STATS      where agml-bench eval stats writes seeds/ and exp24/      default research/reports/stats
#   AGML_BENCH_OUT        tables, figures, numbers.json, drivers.json               default research/paper
set -euo pipefail
cd "$(dirname "$0")/../../.."
export AGML_BENCH_SEEDS=${AGML_BENCH_SEEDS:-runs/exp/seeds}
export AGML_BENCH_EXP24=${AGML_BENCH_EXP24:-runs/exp24}
export AGML_BENCH_BASELINES=${AGML_BENCH_BASELINES:-runs/baselines}
export AGML_BENCH_YOLO=${AGML_BENCH_YOLO:-runs/yolo11s-shared}
export AGML_BENCH_STATS=${AGML_BENCH_STATS:-research/reports/stats}
export AGML_BENCH_OUT=${AGML_BENCH_OUT:-research/paper}
S=research/scripts/paper

# 1. Statistics (bootstrap CIs, paired tests, NOTA/IDK behaviour, seed and option-order stability).
uv run agml-bench eval stats --runs "$AGML_BENCH_SEEDS" --out "$AGML_BENCH_STATS/seeds" \
  --title "Experiment 1: generation seeds (judge v4)"
uv run agml-bench eval stats --runs "$AGML_BENCH_EXP24" --runs "$AGML_BENCH_SEEDS/s0" \
  --out "$AGML_BENCH_STATS/exp24" --title "Experiments 2-4: option order, NOTA rate, IDK removed"

# 2. Tables, figures 4-7, numbers.json and drivers.json.
uv run --with matplotlib python $S/make_assets.py > /dev/null   # tables, Figures 4-5, numbers.json
uv run --with matplotlib python $S/make_behaviour.py            # Figure 6
uv run --with matplotlib python $S/make_position.py             # Figure 7
uv run --with numpy python $S/make_drivers.py > /dev/null       # Table C1, drivers.json

# 3. Compare every computed number with the paper's (research/scripts/paper/reference/).
uv run python $S/check_reference.py
