#!/bin/bash
# Neural RBN on PTB: run line $SLURM_ARRAY_TASK_ID (0-based) of a config file: "<run name> <train_neural.py args...>"
# usage: sbatch --array=0-N%K run_neural.sbatch <config file>   (partition/QOS can be overridden on the command line)
# other GPU scripts with the same --ptb/--out/--device arguments: sbatch --export=ALL,SCRIPT=discriminator.py ...
#SBATCH -J rbn-neural
#SBATCH -p res-gpu-small
#SBATCH --qos short
#SBATCH --gres gpu:1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 24:00:00
#SBATCH -o /home2/ktxg52/claude-projects/recursive-bayesian-networks/slurm-logs/%x-%A_%a.out
P=/home2/ktxg52/claude-projects/recursive-bayesian-networks
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
NAME=${LINE%% *}
ARGS=""
[[ "$LINE" == *" "* ]] && ARGS=${LINE#* }
if [[ -z "$NAME" ]]; then echo "no config line $SLURM_ARRAY_TASK_ID in $1"; exit 1; fi
echo "$NAME: $ARGS"
cd $P/RBN/experiments/ptb
# re-running the same line resumes from $P/work/runs/$NAME/checkpoint.pt
$P/venv/bin/python -W ignore -u ${SCRIPT:-train_neural.py} --ptb $P/work/ptb.pkl --out $P/work/runs/$NAME --device cuda $ARGS
exit $?
