#!/bin/bash
#SBATCH -J rbn-base
#SBATCH -p cpu
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 01:00:00
#SBATCH -o /home2/ktxg52/claude-projects/recursive-bayesian-networks/slurm-logs/%x-%j.out
P=/home2/ktxg52/claude-projects/recursive-bayesian-networks
cd $P/RBN/experiments/ptb
$P/venv/bin/python -W ignore -u baselines.py $P/work/ptb.pkl $P/work/emb $P/work/baselines_len${1:-10}.json ${1:-10}
exit $?
