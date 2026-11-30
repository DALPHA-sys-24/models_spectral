#!/bin/bash
#SBATCH --job-name=spectral_tune
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-5
#SBATCH --output=Outputs/tune_%A_%a.out
#SBATCH --error=Logs/tune_%A_%a.err

# =============================================================================
# RECHERCHE D'HYPERPARAMETRES : une tâche = un dataset x un worker
# 3 datasets × 2 workers = 6 tâches -> --array=0-5
# Les workers d'un dataset partagent la même étude (runs_tuning/<dataset>/<arch>_<config>/).
# À lancer depuis models_spectral/ :
#   jid=$(sbatch --parsable scripts/slurm/tune.sh)
#   sbatch --dependency=afterok:$jid scripts/slurm/train.sh     (avec MODEL_TUNER=1 dans train.sh)
# Une tâche relancée ne refait que ses essais manquants.
# Optuna : module Optuna/3.5.0-foss-2023a (chargé plus bas).
# =============================================================================
DATASETS=("mnist" "fashion_mnist" "cifar10")
N_WORKERS=2                  # workers par dataset (essais en parallèle sur la même étude)
N_TRIALS=10                  # essais par worker

N_DATASETS=${#DATASETS[@]}
# N_TOTAL = N_DATASETS × N_WORKERS (valeur actuelle : 6 → --array=0-5)

# =============================================================================
# RECHERCHE (espace de recherche et recette de base : configs/tune/$TUNE_CONFIG.yaml)
# =============================================================================
TUNE_CONFIG="default"
ARCH="spectral_resnet20"
SPECTRAL_CONFIG="default"
TRIAL_EPOCHS=15              # durée d'un essai
TUNING_DIR="runs_tuning"
TUNING_TAG=""                # même valeur dans train.sh
VERBOSE=2

mkdir -p Outputs Logs

DATASET_IDX=$((SLURM_ARRAY_TASK_ID / N_WORKERS))
WORKER=$((SLURM_ARRAY_TASK_ID % N_WORKERS))
DATASET=${DATASETS[$DATASET_IDX]}

# =============================================================================
# CHARGEMENT DES MODULES (modules de Lyra, sans environnement virtuel)
# =============================================================================
module --force purge
ml releases/2023a
ml tis/2025
ml CUDA/12.1.1
ml Python/3.11.3-GCCcore-12.3.0
ml SciPy-bundle/2023.07-gfbf-2023a
ml TensorFlow/2.15.1-foss-2023a-CUDA-12.1.1
ml matplotlib/3.7.2
ml Seaborn/0.13.2-gfbf-2023a
ml scikit-learn/1.3.1-gfbf-2023a
ml Optuna/3.5.0-foss-2023a

echo "=========================================="
echo "SPECTRAL : RECHERCHE D'HYPERPARAMETRES"
echo "=========================================="
echo "Date: $(date)"
echo "Job: $SLURM_ARRAY_TASK_ID / $((N_DATASETS * N_WORKERS - 1))"
echo "Dataset: $DATASET | worker $((WORKER + 1))/$N_WORKERS | $N_TRIALS essais de $TRIAL_EPOCHS epochs"
echo "=========================================="
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader 2>/dev/null || echo "No GPU"

export TF_GPU_ALLOCATOR=cuda_malloc_async
export TF_CPP_MIN_LOG_LEVEL=2

COMMON=(--config "$TUNE_CONFIG" --dataset "$DATASET" --arch "$ARCH" --spectral_config "$SPECTRAL_CONFIG"
        --epochs "$TRIAL_EPOCHS" --tuning_dir "$TUNING_DIR" --verbose "$VERBOSE")
[ -n "$TUNING_TAG" ] && COMMON+=(--tuning_tag "$TUNING_TAG")

# modèle déjà tuné (complete.json) : la tâche s'arrête tout de suite
python scripts/tune.py "${COMMON[@]}" --n_trials "$N_TRIALS" --worker "$WORKER" --n_workers "$N_WORKERS"
exit_code=$?
# tuned_params.yaml réécrit avec tous les essais terminés jusqu'ici (le dernier worker a tout)
python scripts/tune.py "${COMMON[@]}" --n_trials "$N_TRIALS" --n_workers "$N_WORKERS" --export_only

echo "=========================================="
if [ $exit_code -eq 0 ]; then
    echo "SUCCESS: $DATASET | worker $WORKER"
else
    echo "FAILED: $DATASET | worker $WORKER (code $exit_code)"
fi
echo "Finished: $(date)"
echo "=========================================="
exit $exit_code
