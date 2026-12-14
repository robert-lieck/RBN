#!/bin/bash
#SBATCH -J rbn-emb
#SBATCH -p cpu
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 01:00:00
#SBATCH -o /home2/ktxg52/claude-projects/recursive-bayesian-networks/slurm-logs/%x-%j.out
P=/home2/ktxg52/claude-projects/recursive-bayesian-networks
export GENSIM_DATA_DIR=$P/work/gensim-data
$P/venv/bin/python -u $P/RBN/experiments/ptb/embeddings.py $P/work/ptb.pkl $P/work/emb w2v glove
rc=$?
rm -rf $P/work/gensim-data/*/*.gz 2>/dev/null
exit $rc
