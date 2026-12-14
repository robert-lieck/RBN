#!/bin/bash
# usage: sbatch diagnose.sbatch <out.json> <run dir> [<run dir> ...]
#SBATCH -J rbn-diag
#SBATCH -p cpu
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 02:00:00
#SBATCH -o /home2/ktxg52/claude-projects/recursive-bayesian-networks/slurm-logs/%x-%j.out
P=/home2/ktxg52/claude-projects/recursive-bayesian-networks
OUT=$1; shift
cd $P/RBN/experiments/ptb
DIAG_OUT=$OUT $P/venv/bin/python -W ignore -u diagnose.py $P/work/ptb.pkl "$@"
exit $?
