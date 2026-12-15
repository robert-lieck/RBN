#!/bin/bash
# usage: sbatch --array=0-$((8*R-1)) mbr_eval.sbatch <run dir> [<run dir> ...]   (8 chunks per run)
#SBATCH -J rbn-mbr
#SBATCH -p cpu
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 04:00:00
#SBATCH -o /home2/ktxg52/claude-projects/recursive-bayesian-networks/slurm-logs/%x-%A_%a.out
P=/home2/ktxg52/claude-projects/recursive-bayesian-networks
RUNS=("$@")
RUN=${RUNS[$((SLURM_ARRAY_TASK_ID / 8))]}
cd $P/RBN/experiments/ptb
$P/venv/bin/python -W ignore -u mbr_eval.py $P/work/ptb.pkl $RUN $((SLURM_ARRAY_TASK_ID % 8)) 8
exit $?
