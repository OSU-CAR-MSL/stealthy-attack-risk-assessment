#!/bin/bash
# =============================================================================
#  submit_all.sh  --  submit the SAE WCX experiment on OSC (Pitzer).
#
#  Stage 1 (array): the full per-seed pipeline (attack + IDS + risk) for
#                   deployment seeds 0..4, on the gpu partition.
#  Stage 2 (collect): aggregate seed 0 into the master table and build figures.
#                     This is a few seconds of CPU; it does NOT need a GPU or a
#                     separate partition, so it is run with the default routing
#                     (no --partition), which avoids cluster-specific names.
#
#  Usage:  bash submit_all.sh
# =============================================================================
set -euo pipefail
mkdir -p logs figures

# ---- Stage 1: per-seed pipeline array ----
JID=$(sbatch --parsable --export=ALL,STAGE=all run_experiments.slurm)
echo "submitted pipeline array as job ${JID}"

# ---- Stage 2: collect + figures after the array completes ----
#  No --partition / --gpus here: a CPU-only post-processing job uses the
#  account's default routing. If your site requires an explicit partition,
#  add e.g. --partition=<your-cpu-partition> to the line below.
COLLECT=$(sbatch --parsable --dependency=afterok:${JID} \
  --job-name=sae_collect --account=pas1266 \
  --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16GB \
  --time=00:30:00 --output=logs/collect_%A.out \
  --wrap="module load miniconda3/24.1.2-py310; conda activate tft_env_torch; \
          python collect_results.py --out_dir results_seed0; \
          python make_figures.py --out_dir results_seed0 --fig_dir figures" \
  2>/dev/null) && echo "collect job queued as ${COLLECT} (after ${JID})" || {
    echo "NOTE: dependent collect job was not queued (scheduler rejected the"
    echo "      resource request). Just run this yourself once ${JID} finishes:"
    echo "        python collect_results.py --out_dir results_seed0"
    echo "        python make_figures.py --out_dir results_seed0 --fig_dir figures"
}

echo
echo "monitor with:   squeue -u \$USER"
echo "results in:     results_seed0/ ... results_seed4/   figures/"
