# Structure du projet `specprune` (models_spectral)

## 1. Principe

- **Un paquet** (`specprune/`) contient tout le code, rangé par sujet : couches, modèles, données,
  pruning, figures, outils, commandes.
- **Une commande = un nom**, le même partout : `train`, `tune`, `prune`, `plot`, `paper`, `plan`,
  `bench`. Le code est dans `specprune/cli/<nom>.py`, le lanceur dans `scripts/<nom>.py`, les
  configurations dans `configs/<nom>/`. On la lance au choix :
  `python scripts/prune.py ...`, `python -m specprune prune ...` ou `specprune-prune ...`.
- **Configurations en YAML** (`configs/`), lues par `--config` dans toutes les commandes ; la ligne
  de commande l'emporte toujours. Le JSON reste accepté partout.
- **Registres** : architectures, méthodes de pruning, sources de données, commandes. Ajouter une
  entrée suffit pour qu'elle soit acceptée par toutes les commandes.
- Les commandes **écrivent des données** (CSV, JSON, npy, npz). Seuls `plot` et `paper` produisent
  des figures.
- **Aucun `.py` à la racine** : elle ne garde que README, pyproject.toml et les dossiers.

## 2. Arborescence

```
models_spectral/
├── README.md  INSTALL.md  pyproject.toml  .gitignore  .github/workflows/tests.yml
├── requirements/          gpu.txt, cpu.txt
├── configs/               configurations YAML (--config <nom> ou <fichier>)
│   ├── datasets/          réglages propres à un dataset (epochs, augmentation, chance) : cifar10, cifar100,
│   │                      mnist, fashion_mnist, mnist1d ; appliqués par train et tune
│   ├── spectral/          montage couche par couche : default, classique, all_spectral
│   ├── train/             recettes d'entraînement : base (reprise par « defaults: base »), cifar10_resnet20,
│   │                      mnist_resnet20, mnist1d_resnet20
│   ├── tune/              espaces de recherche d'hyperparamètres : default, adamw
│   ├── prune/             réglages de pruning : pre_post_element, global_trained, random_baseline
│   ├── plot/              styles de figures : nature_single
│   ├── paper/             figures et table de l'article : default
│   └── experiments/       séries complètes pour plan (Slurm, local) : serie1
├── scripts/               lanceurs : train.py tune.py prune.py plot.py paper.py plan.py bench.py
│   ├── serie.sh           série complète sur une machine, étape par étape
│   └── slurm/             serie.sh (série complète en un sbatch : plan, étapes chaînées, figures) ;
│                          tune.sh, train.sh, prune.sh, finish.sh (tableaux Slurm écrits à la main)
├── specprune/
│   ├── __main__.py        python -m specprune <commande>
│   ├── layers/            couches spectrales
│   │   ├── base.py               SpectralConvBase : code commun 1D/2D
│   │   ├── speccnn1d.py, speccnn2d.py
│   │   ├── spectral_conv_op.py   W = alpha · phi · (lambda_in − lambda_out)
│   │   └── fast.py               lambda figés (1, 0, 1) -> convolution classique
│   ├── models/            architectures
│   │   ├── registry.py           registre des architectures (spectral_resnet20, ...)
│   │   ├── resnet.py, mobilenet.py, agent.py
│   │   └── blocks.py             blocs + configuration spectrale couche par couche
│   ├── data/              données
│   │   ├── registry.py           registre des sources (register_dataset)
│   │   ├── sources.py            keras, tfds:, npz, folder, mnist1d, ucr:
│   │   ├── stream.py             ImageFiles : lecture en flux (--stream)
│   │   └── loader.py             load_dataset, normalisation, make_tf_datasets
│   ├── tuning/            recherche d'hyperparamètres (même organisation que MultiAgentsAI)
│   │   ├── space.py              espace de recherche : validation, tirage (Optuna ou aléatoire)
│   │   ├── study.py              étude partagée par les workers (study.journal), export
│   │   ├── early_stop.py         arrêt précoce des essais (pruner d'Optuna)
│   │   ├── objective.py          un essai = un modèle entraîné, noté sur la validation
│   │   └── paths.py              runs_tuning/<dataset>/<arch>_<config>/, tuned_params.yaml
│   ├── prune/             pruning
│   │   ├── methods.py            registre des méthodes (register_method), layer_mask, global_masks
│   │   ├── masks.py              choix des couches, compute_masks, apply_masks, masks_for
│   │   ├── freeze.py             freeze_spectral, assign_spectral_weights (post-training)
│   │   └── config.py             PruneConfig (config.json["args"] d'un pruning)
│   ├── plotting/          figures (style Nature Communications)
│   │   ├── style.py              Style, save
│   │   ├── curves.py             précision selon p, courbes d'entraînement
│   │   └── masks.py              masques, fractions par couche, ce que voit un filtre
│   ├── training/          entraînement (même découpage que MultiAgentsAI)
│   │   ├── device.py             setup_device : GPU, croissance mémoire, précision mixte
│   │   ├── optimizers.py         optimiseur, schedules, warmup, compile_agent, recipe_from_run
│   │   └── runner.py             un run complet (run), groupes de graines, reprise (resume)
│   ├── runs.py            sauvegarde / rechargement d'un run, géométrie des couches
│   ├── checks.py          vérifications (runs comparables, format des dossiers)
│   ├── utils/             log.py (messages), configio.py (YAML / JSON, héritage defaults:), compat.py (Keras 2),
│   │                      names.py (noms de dossiers), shard.py (--shard k/n)
│   └── cli/               une commande par fichier (options et lancement seulement) ; __init__.py =
│                          registre COMMANDS ; common.py = parser avec --config et configs/datasets/
├── notebooks/             analyse_lambda_in.ipynb (généré par make_notebook.py)
├── tests/                 test_models, test_pruning, test_data, test_configs, test_paper, test_pipeline, test_tuning
└── docs/                  GUIDE.md (guide complet), STRUCTURE.md (ce fichier), images/
```

## 3. Chaîne de traitement

```
scripts/tune.py    ->  runs_tuning/<dataset>/<arch>_<config spectrale>[_<tag>]/   (train --model_tuner le relit)
scripts/train.py   ->  runs/<groupe>/seed<k>/
scripts/prune.py   ->  runs_pruning/<dataset>_<arch>_<mode>[_random]_<date>/
scripts/plot.py    ->  <dossier>/figures/
scripts/paper.py   ->  paper_figures/
scripts/plan.py    ->  jobs/<série>/     (tâches Slurm ou locales des quatre étapes)
```

| Dossier | Contenu |
|---|---|
| `runs/<groupe>/seed<k>/` | `config.json`, `spectral_config.json` (copie JSON), `weights.weights.h5`, `history.csv`, `spectral/<couche>_lambda_in.npy` |
| `runs_tuning/<dataset>/<arch>_<config>/` | `config.json`, `study.journal` (ou `trials.jsonl` sans Optuna), `trials.csv`, `best.json`, `tuned_params.yaml`, `trials/trial_<n>.csv` |
| `runs_pruning/<nom>/` | `config.json`, `results.csv` (ou `results_part<k>.csv`), `summary.csv`, `<run>/masks/p0.50.npz`, `<run>/masks/layers.json`, `<run>/post/p0.50_r0/history.csv` |
| `paper_figures/` | `importance_*`, `masks_*`, `data_*`, `accuracy_*`, `table.csv`, `table.tex`, `settings.json` |

Les dossiers déjà produits gardent leur format : les anciens runs et prunings se relisent tels quels.

## 4. Nomenclature

**Fichiers et dossiers**

| Quoi | Règle | Exemple |
|---|---|---|
| Commande | un verbe ou un nom court, identique partout | `prune` : `cli/prune.py`, `scripts/prune.py`, `configs/prune/` |
| Module | nom au singulier du sujet, en minuscules | `stream.py`, `freeze.py` |
| Paquet | un sujet, fichiers par sous-sujet | `prune/methods.py`, `prune/masks.py` |
| Registre | `registry.py` dans le paquet, fonction `register_<chose>` | `data/registry.py`, `register_dataset` |
| Configuration | `configs/<commande>/<nom>.yaml`, nom en `snake_case` qui dit ce qu'elle fait | `configs/train/cifar10_resnet20.yaml` |
| Configuration spectrale | `configs/spectral/<montage>.yaml` | `default`, `classique`, `all_spectral` |
| Test | `tests/test_<sujet>.py` | `test_configs.py` |

**Poids d'une couche spectrale** (F filtres, C canaux vus par filtre = C_in / groups) :

| Nom dans le code | Forme | Rôle | Neutre |
|---|---|---|---|
| `phi_weights` (Φ) | (F, C, K) ou (F, C, Kh, Kw) | filtres de convolution | — |
| `lambda_in` | (F, C, L), L = positions d'entrée avec padding | pondère chaque entrée | 1 |
| `lambda_out` | (F, C, O), O = positions de sortie | module chaque sortie | 0 |
| `alpha` | (F, C, O) | agrège les canaux à chaque sortie | 1 |

**Pruning**

| Terme | Sens |
|---|---|
| `p` | fraction retirée (0 = rien, 1 = tout) |
| `--param` | poids élagué : `lambda_in`, `lambda_out` ou `alpha` |
| `--method` | `gradient` (poids par poids, par filtre), `element` (pixel par filtre), `mixte` (pixel commun à tous les filtres), ou une méthode ajoutée au registre |
| `--scope` | `layer` (seuil par couche, défaut) ou `global` (un seuil pour toutes les couches) |
| `--layers` | `trained`, `*`, `0`, `1-5`, `0,3` : indices de convolution |
| `--criterion` | `percentile` (défaut) ou `rank` |
| `mode` | `pre` : élagage puis test direct ; `post` : élagage, λ et α figés, Φ réentraîné |
| `--random_baseline` | masque de contrôle : même structure, choix au hasard |
| masque `M` | `True` = gardé, `False` = mis à zéro |
| `valid` (𝒱) | positions de lambda_in qui voient l'image (padding exclu) |
| N_used / N_filter | pixels utilisés par au moins un filtre / en moyenne par filtre |

**Noms produits par le code**
- Architectures : `spectral_<famille><taille>`, par exemple `spectral_resnet20`. Seuls des modèles spectraux existent ; le modèle classique, c'est λ figés à (1, 0, 1) (`configs/spectral/classique.yaml`).
- Couches : `spec_cnn2d`, `spec_cnn2d_1`… (noms Keras), repérées dans les options par leur indice de convolution (0 = première couche).
- Dossiers de run : `seed<k>` dans un groupe `<nom>` ; dossiers de pruning : `<dataset>_<arch>_<mode>_<date>` (suffixe `_random` pour le contrôle).
- Méthodes dans les figures : Gradient, Element, Mixed (en anglais) ; `mixte` dans le code.
- Langue : code et messages en français, docstrings des couches et textes des figures en anglais.

## 5. Anciens noms

| Avant | Maintenant |
|---|---|
| `python run_experiment.py` | `python scripts/train.py` (ou `python -m specprune train`) |
| `python search_hparams.py`, puis `scripts/search.py` | `python scripts/tune.py` (Optuna), repris par `train --model_tuner` |
| `specprune/training.py` | paquet `specprune/training/` (mêmes imports : `from specprune.training import compile_agent`) |
| Installation dans le GUIDE | `INSTALL.md` |
| `python pruning.py` | `python scripts/prune.py` |
| `python plot_results.py` | `python scripts/plot.py` |
| `python paper_results.py` | `python scripts/paper.py` |
| `python plan_experiments.py experiments/exemple.json` | `python scripts/plan.py serie1` |
| `python bench_memory.py` | `python scripts/bench.py` |
| `configs/spectral_config.json` | `configs/spectral/default.yaml` (l'ancien nom est encore compris) |
| `configs/classique.json`, `configs/all_spectral.json` | `configs/spectral/classique.yaml`, `configs/spectral/all_spectral.yaml` |
| `experiments/slurm/`, `experiments/serie.sh` | `scripts/slurm/`, `scripts/serie.sh` |
| `requirements_gpu.txt`, `requirements_cpu.txt` | `requirements/gpu.txt`, `requirements/cpu.txt` |
| `specprune/data.py`, `prune.py`, `plotting.py` | paquets `specprune/data/`, `prune/`, `plotting/` (mêmes imports : `from specprune.prune import ...`) |
| `specprune/log.py`, `compat.py`, `config.py` | `specprune/utils/log.py`, `utils/compat.py`, `prune/config.py` |
