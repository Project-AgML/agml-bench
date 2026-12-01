# Paper experiments

Frozen paper version: tag `paper-v1` in plant-ai-biophysics-lab/AGgentic-benchmarks.

## Runs

```bash
DATA=/path/to/data_dir

DATA=$DATA research/scripts/run_plan.sh research/experiments/seeds.plan     # Experiment 1
DATA=$DATA research/scripts/run_plan.sh research/experiments/exp24.plan     # Experiments 2-4
for s in 0 1 2; do uv run agml-bench eval baseline --data-dir $DATA --kind chance --gen-seed $s --out runs/baselines/chance/s$s; done
```

YOLO11 baselines (farm, Slurm):

```bash
J=$(sbatch --parsable research/scripts/farm_sample_train.sh)
sbatch --dependency=afterok:$J --export=ALL,YOLO_CMD=yolo-shared,YOLO_SIZE=s,PER_GPU=2 research/scripts/farm_yolo.sh research/experiments/yolo_shared.plan
```

## Reproduce

Statistics, tables, Figures 4-7 and every number the paper quotes, from the runs above (CPU only):

```bash
bash research/scripts/paper/reproduce.sh                                    # writes research/paper/, compares with the paper
AGML_BENCH_SEEDS=<Exp. 1 runs> AGML_BENCH_EXP24=<Exp. 2-4 runs> \
  AGML_BENCH_BASELINES=<baseline runs> AGML_BENCH_YOLO=<YOLO runs> bash research/scripts/paper/reproduce.sh
```

Paper answers through `agml-full-v1` (scores unchanged):

```bash
uv run python research/scripts/replay_paper.py --data-dir $DATA
```
