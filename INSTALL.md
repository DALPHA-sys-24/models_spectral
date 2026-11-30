# Installation de specprune (models_spectral)

Python 3.10 à 3.13, TensorFlow 2.15 à 2.21. Trois cas : une machine avec GPU (Linux ou WSL2), une
machine sans GPU (Windows, pour les notebooks), le cluster Lyra (modules, sans environnement virtuel).
Ensuite, vérifier l'installation avec les tests (dernière section).

## 1. Linux ou WSL2 avec une carte NVIDIA

Côté Windows, il faut seulement un pilote NVIDIA récent qui prend en charge WSL. N'installer ni pilote
ni CUDA dans Ubuntu : `tensorflow[and-cuda]` apporte CUDA 12 et cuDNN 9 par pip.

```bash
python3 -m venv ~/venvs/spectral && source ~/venvs/spectral/bin/activate
pip install --upgrade pip
pip install -r requirements/gpu.txt          # TensorFlow, numpy, matplotlib, PyYAML, Optuna
pip install -e .                             # facultatif : import specprune et commandes specprune-*
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

## 2. Windows sans GPU (notebooks)

```bat
py -m venv %USERPROFILE%\venvs\spectral-cpu
%USERPROFILE%\venvs\spectral-cpu\Scripts\activate
pip install -r requirements\cpu.txt
cd notebooks && jupyter notebook analyse_lambda_in.ipynb
```

Dans le notebook, mettre `DEVICE = "/CPU:0"` (cellule Paramètres).

## 3. Cluster Lyra (CECI)

Pas d'environnement virtuel : les modules du cluster suffisent (testés). Ce sont les mêmes que ceux
chargés par `scripts/slurm/*.sh` et par les tâches écrites par `scripts/plan.py` (lignes `setup`) ;
les jobs les chargent eux-mêmes. Série complète en un seul sbatch, depuis `models_spectral/` :
`sbatch scripts/slurm/serie.sh`.

```bash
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
```

- **PyYAML** n'est pas nécessaire : les fichiers de `configs/` sont lus par un lecteur intégré.
- **Optuna** est un module de Lyra (`ml Optuna/3.5.0-foss-2023a`, dans la liste ci-dessus), chargé
  par tous les scripts. Sans lui, `scripts/tune.py` ferait une recherche aléatoire, sans arrêt précoce.
- **`pip install -e . --no-deps`** est facultatif. `--no-deps` garde le TensorFlow 2.15 du module.
- **Les datasets** sont à télécharger depuis le nœud de connexion (les nœuds de calcul n'ont souvent
  pas internet) : `bash jobs/<série>/prefetch.sh`, écrit par `scripts/plan.py`.

## 4. Sans pip install -e .

Les lanceurs de `scripts/` marchent sans installation, depuis n'importe quel dossier :
`python scripts/train.py ...`. `pip install -e .` ajoute `import specprune` partout, ainsi que les
commandes `specprune <commande>` et `specprune-<commande>`.
`pyproject.toml` accepte TensorFlow 2.15 à 2.21, alors que `requirements/*.txt` fixent la version
exacte testée sur la machine locale.

## 5. Vérifier

```bash
pip install pytest
pytest                                    # chaîne complète sur données synthétiques (CPU, ~20 min)
pytest tests/test_configs.py              # rapide : configurations et commandes
```
