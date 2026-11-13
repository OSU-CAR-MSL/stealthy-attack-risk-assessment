#!/bin/bash
#SBATCH --job-name=sae_wcx
#SBATCH --account=pas1266
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24GB
#SBATCH --time=04:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mairajuddin.1@osu.edu
#SBATCH --output=logs/slurm_%A_%a.out
#SBATCH --array=0-4
# =============================================================================
#  SAE WCX -- CPU-ONLY pipeline (no GPU request -> default CPU/backfill routing,
#  which schedules far faster than the gpu partition on Pitzer).
#
#  The detectors are small LSTM/GRU nets; PyTorch runs them on CPU in minutes.
#  No --partition and no --gpus-per-node are set, so the scheduler routes to
#  whatever CPU partition is free (serial/parallel/backfill), the same way the
#  collect job does. If your project needs an explicit CPU partition, add
#  e.g.  #SBATCH --partition=<your-cpu-partition>.
#
#  Each array task i runs the full per-seed pipeline into results_seed<i>.
#  SUBMIT:   bash submit_all.sh
# =============================================================================

module load miniconda3/24.1.2-py310
conda activate tft_env_torch

cd $SLURM_SUBMIT_DIR
mkdir -p logs figures

# use all allocated CPU cores for PyTorch / numpy
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

SEED=${SLURM_ARRAY_TASK_ID:-0}
OUT="results_seed${SEED}"
mkdir -p "$OUT"

echo "Running on $(hostname)  |  seed ${SEED}  |  CPU-only  |  started $(date)"
COMMON="--n_train 40000 --n_dep 12000 --k0_frac 0.20 --p 40 --dep_seed ${SEED}"

if [ "${STAGE:-all}" = "attack" ] || [ "${STAGE:-all}" = "all" ]; then
    python varx_attack_lateral.py --out_dir "$OUT" --sweep $COMMON
fi
if [ "${STAGE:-all}" = "ids" ] || [ "${STAGE:-all}" = "all" ]; then
    python ids_eval_lateral.py --out_dir "$OUT" --ids_epochs 30 --full_detectors $COMMON
fi
if [ "${STAGE:-all}" = "risk" ] || [ "${STAGE:-all}" = "all" ]; then
    python risk_scoring.py --out_dir "$OUT"
fi

echo "Finished at $(date)"
