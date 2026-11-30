#!/bin/bash
#SBATCH --job-name=spectral_serie
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=Outputs/serie_%j.out
#SBATCH --error=Logs/serie_%j.err

# =============================================================================
# SERIE COMPLETE EN UN SEUL SBATCH : tuning des hyperparamètres -> entraînement -> pruning -> figures
# À lancer depuis models_spectral/ :
#   sbatch scripts/slurm/serie.sh            # configs/experiments/serie1.yaml
#   sbatch scripts/slurm/serie.sh serie2     # une autre série de configs/experiments/
# Ce petit job (sans GPU) :
#   1. écrit les tâches de la série (python scripts/plan.py <série> -> jobs/<série>/)
#   2. télécharge les datasets s'ils ne sont pas déjà dans ~/.keras/datasets/
#   3. soumet les étapes, chaînées : tune, tune_export, train, prepare, prune, finish ; dans chaque
#      étape, les tâches tournent en parallèle (une par GPU)
#   4. soumet les figures de l'article (scripts/paper.py) après la dernière étape
# Relancer ce script ne refait que ce qui manque (modèle déjà tuné, runs finis, p déjà faits).
# Suivi : squeue -u $USER ; journaux : jobs/<série>/logs/ et Outputs/
# =============================================================================
SERIE=${1:-serie1}

cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
mkdir -p Outputs Logs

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
export TF_CPP_MIN_LOG_LEVEL=2

set -eo pipefail
echo "=========================================="
echo "SERIE $SERIE : $(date)"
echo "=========================================="

# 1. Tâches de la série
python scripts/plan.py "$SERIE"
JOBS="jobs/$SERIE"

# 2. Datasets (les nœuds de calcul n'ont pas toujours internet)
if ! bash "$JOBS/prefetch.sh"; then
    echo "ECHEC du téléchargement des datasets depuis ce nœud (pas d'accès internet ?)."
    echo "Lancer une fois sur le nœud de connexion : bash $JOBS/prefetch.sh"
    echo "puis relancer : sbatch scripts/slurm/serie.sh $SERIE"
    exit 1
fi

# 3. Étapes chaînées (afterok)
OUT=$(bash "$JOBS/soumission.sh")
echo "$OUT"
LAST=$(echo "$OUT" | awk '/: job [0-9]+/ {id=$NF} END {print id}')

# 4. Figures de l'article après la dernière étape
if [ -n "$LAST" ]; then
    PAPER=$(sbatch --parsable --dependency=afterok:"$LAST" --job-name="${SERIE}_paper" \
        --partition=batch --ntasks=1 --cpus-per-task=2 --mem=16G --time=01:00:00 \
        --output="$JOBS/logs/paper_%j.out" \
        --wrap="module --force purge; ml releases/2023a; ml tis/2025; ml Python/3.11.3-GCCcore-12.3.0; ml SciPy-bundle/2023.07-gfbf-2023a; ml TensorFlow/2.15.1-foss-2023a-CUDA-12.1.1; ml matplotlib/3.7.2; ml Seaborn/0.13.2-gfbf-2023a; cd $(pwd) && python scripts/paper.py")
    echo "paper : job $PAPER (après le job $LAST) -> paper_figures/"
fi
echo "Suivi : squeue -u \$USER ; journaux : $JOBS/logs/"
