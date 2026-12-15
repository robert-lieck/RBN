#!/bin/bash
# usage: sbatch gold_rank.sbatch <out.json> <run dir> [<run dir> ...]
#SBATCH -J rbn-rank
#SBATCH -p cpu
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 02:00:00
#SBATCH -o /home2/ktxg52/claude-projects/recursive-bayesian-networks/slurm-logs/%x-%j.out
P=/home2/ktxg52/claude-projects/recursive-bayesian-networks
OUT=$1; shift
cd $P/RBN/experiments/ptb
$P/venv/bin/python -W ignore -u gold_rank.py $P/work/ptb.pkl $OUT "$@"
exit $?
