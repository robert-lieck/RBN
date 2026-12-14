#!/bin/bash
# Run line $SLURM_ARRAY_TASK_ID (0-based) of a config file: "<run name> <train.py args...>"
# usage: sbatch --array=0-N%K run_array.sbatch <config file>
#SBATCH -p cpu
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 04:00:00
#SBATCH -o /home2/ktxg52/claude-projects/recursive-bayesian-networks/slurm-logs/%x-%A_%a.out
P=/home2/ktxg52/claude-projects/recursive-bayesian-networks
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
NAME=${LINE%% *}
ARGS=${LINE#* }
echo "$NAME: $ARGS"
cd $P/RBN/experiments/ptb
$P/venv/bin/python -W ignore -u train.py --ptb $P/work/ptb.pkl --out $P/work/runs/$NAME $ARGS
exit $?
