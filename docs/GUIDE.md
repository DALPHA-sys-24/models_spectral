# Guide d'utilisation de specprune

Guide complet du code (présentation générale, installation rapide et citation : [README](../README.md)).

Modèles de référence (ResNet, MobileNet) dont toutes les convolutions sont spectrales :
`SpecCnn2D` pour des images, `SpecCnn1D` pour des signaux (choix automatique d'après les données).
Un fichier de configuration dit, couche par couche, quels poids sont entraînés (phi, lambda_in,
lambda_out, alpha). Après l'entraînement, les poids lambda_in servent au pruning d'ordre p.

## Installation

Voir [INSTALL.md](../INSTALL.md) : machine avec GPU (Linux, WSL2), Windows sans GPU (notebooks),
cluster Lyra (modules, Optuna facultatif). En bref :

```bash
pip install -r requirements/gpu.txt    # GPU (requirements/cpu.txt sans GPU)
pip install -e .                       # facultatif : import specprune et commandes specprune-*
```

## Arborescence et commandes

Arborescence complète, nomenclature et correspondance avec les anciens noms :
[STRUCTURE.md](STRUCTURE.md). En bref :

```
models_spectral/
├── configs/      configurations YAML : datasets/, spectral/, train/, tune/, prune/, plot/, paper/, experiments/
├── scripts/      lanceurs (train.py, prune.py, plot.py...), serie.sh, slurm/
├── specprune/    le paquet : layers/, models/, data/, training/, tuning/, prune/, plotting/, utils/, cli/
├── notebooks/    analyse_lambda_in.ipynb
├── tests/        pytest
└── docs/         ce guide, STRUCTURE.md
```

Chaque commande porte le même nom partout (code `specprune/cli/<nom>.py`, lanceur
`scripts/<nom>.py`, configurations `configs/<nom>/`) et se lance au choix de trois façons :

| Commande | Rôle | Lancement |
|---|---|---|
| `train` | entraîner un ou plusieurs runs | `python scripts/train.py`, `python -m specprune train`, `specprune-train` |
| `tune` | tuner les hyperparamètres d'un modèle (Optuna), repris par `train --model_tuner` | `python scripts/tune.py` ... |
| `prune` | pruning d'ordre p, pré et/ou post | `python scripts/prune.py` ... |
| `plot` | figures (pruning, history, masks, layers, filters) | `python scripts/plot.py` ... |
| `paper` | figures et table de l'article | `python scripts/paper.py` ... |
| `plan` | série découpée en tâches (Slurm, local) | `python scripts/plan.py` ... |
| `bench` | mémoire des couches spectrales | `python scripts/bench.py` ... |

`python -m specprune` (depuis `models_spectral/`, ou partout après `pip install -e .`) liste les commandes.

Les résultats vont dans `runs/`, `runs_tuning/` et `runs_pruning/` (ignorés par git).

## Configurations YAML (--config)

Toutes les commandes acceptent `--config` : un fichier YAML (ou JSON) d'options, ou le nom d'un
fichier de `configs/<commande>/`. Les clés sont les noms des options, sans `--` ; `--config` se
répète (le dernier fichier l'emporte) et une option donnée en ligne de commande l'emporte toujours.
Une clé inconnue ou une valeur hors choix arrête la commande avec un message.

```bash
python scripts/train.py --config cifar10_resnet20                 # configs/train/cifar10_resnet20.yaml
python scripts/train.py --config cifar10_resnet20 --epochs 5      # même recette, 5 epochs
python scripts/prune.py runs/c10/seed* --config pre_post_element --method mixte
python scripts/plot.py pruning runs_pruning/<dossier> --config nature_single
python scripts/train.py --config mes_reglages.yaml                # un fichier à soi, n'importe où
```

```yaml
# configs/train/cifar10_resnet20.yaml
defaults: base                  # reprend configs/train/base.yaml (arch, spectral_config, lr, batch, n_runs, seed)
dataset: cifar10
epochs: 50
```

**Héritage.** `defaults: base` (ou une liste, `defaults: [base, autre]`) reprend d'abord ces fichiers,
cherchés à côté du fichier puis dans `configs/<commande>/`. Les clés du fichier l'emportent, et les
dictionnaires imbriqués, comme `slurm:` dans un plan, sont fusionnés clé par clé.

**Réglages d'un dataset.** `train` et `tune` appliquent `configs/datasets/<dataset>.yaml` s'il existe :
epochs, augmentation et crop propres au dataset (mnist et fashion_mnist : 50 epochs ; mnist1d : 100 ;
cifar10 et cifar100 : 200). Ce fichier donne aussi `chance`, le niveau du hasard que `plan` met sur
les figures. Ordre de priorité : défauts < dataset < `--config` < valeurs tunées (`--model_tuner`) <
ligne de commande. `--dataset_config none` ignore le fichier ; `--dataset_config <nom>` en prend un
autre. Pour un nouveau dataset, ajouter `configs/datasets/<nom>.yaml`, où `ucr:GunPoint` s'écrit
`ucr_GunPoint`.

Le fichier utilisé est noté dans `config.json` du run ou du pruning (clé `config`). PyYAML lit les
fichiers s'il est installé ; sinon (modules de Lyra) un lecteur intégré prend le relais pour ce
qu'utilisent les fichiers de `configs/` (dictionnaires, listes, nombres, booléens, commentaires). En
YAML, écrire `1.0e-2` et non `1e-2`, que YAML lit comme du texte.

## Déroulement

### 1. Entraîner

```bash
python scripts/train.py --dataset cifar10 --arch spectral_resnet20 --spectral_config configs/spectral/default.yaml
python scripts/train.py --dataset mnist1d --arch spectral_resnet20          # signaux téléchargés
python scripts/train.py --dataset npz --data_path signaux.npz --modality signal
```

Chaque run crée `runs/<dataset>_<arch>_<date>/` : `config.json` (tout ce qu'il faut pour
rejouer le run), `spectral_config.json` (copie), `weights.weights.h5` (poids finaux),
`spectral/<couche>_lambda_in.npy` (lambda_in bruts en fin d'entraînement, et `epoch_000/` avant),
`history.csv`, `metrics.json`. Rejouer : `python scripts/train.py --from_config runs/<run>/config.json`.

Plusieurs runs identiques (graines 42, 43, ...) avec `--n_runs` :

```bash
python scripts/train.py --dataset cifar10 --lr 0.1 --batch_size 128 --epochs 20 --n_runs 5 --run_name cifar10_5seeds
# -> runs/cifar10_5seeds/seed42/ ... seed46/
python scripts/prune.py runs/cifar10_5seeds/seed* --mode pre
```

Un run interrompu (coupure, Ctrl-C, machine arrêtée) reprend à la dernière epoch terminée : un
point de reprise est écrit à chaque epoch dans `<run>/backup/` (effacé à la fin du run).

```bash
python scripts/train.py --resume runs/<run>              # un run
python scripts/train.py --resume runs/cifar10_5seeds     # un groupe --n_runs : runs non terminés
```

Grand dossier d'images (`--dataset folder`) qui ne tient pas en mémoire : `--stream` laisse
les images sur le disque et les lit par lot pendant l'entraînement (tf.data). Moyenne et écart-type
sont calculés sur au plus 20 000 images du train tirées avec la graine (exacts en dessous), et le
pruning, les figures et les notebooks relisent le run de la même façon, sans option à ajouter.

```bash
python scripts/train.py --dataset folder --data_path mes_images/ --stream --image_size 64
```


#### Hyperparamètres tunés (tune, --model_tuner)

`scripts/tune.py` cherche la recette d'un modèle, c'est-à-dire un dataset, une architecture et une
configuration spectrale. Chaque essai entraîne le modèle `--epochs` epochs (15 par défaut) avec des
valeurs tirées dans l'espace de recherche, et le note sur une validation prise sur le train
(`--val_split 0.1`). Le test n'est jamais utilisé. Avec Optuna (`pip install optuna`), le sampler
est TPE et les essais peu prometteurs sont arrêtés tôt (pruner median). Sans Optuna, par exemple
avec les modules de Lyra, la recherche est aléatoire.

```bash
python scripts/tune.py --dataset mnist --arch spectral_resnet20 --n_trials 30
# -> runs_tuning/mnist/spectral_resnet20_default/tuned_params.yaml
python scripts/train.py --dataset mnist --arch spectral_resnet20 --model_tuner --epochs 50
```

L'espace de recherche et la recette de base sont dans `configs/tune/default.yaml` (lr, weight_decay,
batch_size, label_smoothing) ; `--config adamw` en donne un autre. Les clés sont des options de
`train` : `{type: float|int, low, high, log, step}` ou `{type: categorical, choices}`.
`tuned_params.yaml` contient les valeurs trouvées et le reste de la recette des essais (optimizer,
momentum, schedule, dropout...), mais pas epochs.

Avec `--model_tuner`, `train` cherche `runs_tuning/<dataset>/<arch>_<config spectrale>[_<tuning_tag>]/tuned_params.yaml`.
Sans ce fichier, il prévient et garde les valeurs par défaut ; sans `--model_tuner`, il ne le cherche pas.
L'ordre de priorité est : défauts < `--from_config` < `--config` < valeurs tunées < options écrites
en ligne de commande. Le fichier utilisé et les valeurs reprises sont notés dans
`config.json["tuned_params"]`. `--tuned_params FICHIER` désigne un fichier précis.

Plusieurs workers peuvent partager une étude (`study.journal`), en même temps ou l'un après
l'autre, chacun avec sa graine (`--worker k`, `--n_workers N`). Relancé, un worker ne fait que ses
essais manquants. Une fois que les N workers ont fait leurs essais, la recherche est notée finie
(`complete.json`). Ensuite, `tune` ne refait plus rien pour ce modèle : il s'arrête tout de suite,
même lancé par une autre série. `--retune` complète l'étude, et `--tuning_tag` en ouvre une autre.
`--export_only` réécrit `trials.csv`, `best.json` (avec l'importance des hyperparamètres) et
`tuned_params.yaml`. Sur Slurm, utiliser `scripts/slurm/tune.sh` puis `train.sh` avec
`MODEL_TUNER=1`, ou une section `tune:` dans un plan (voir « Cluster (Slurm) et calcul en parallèle »).

### 2. Pruning d'ordre p

```bash
# pré-training : pruning des lambda_in du modèle entraîné, prédiction directe sur le test
python scripts/prune.py runs/<run>

# post-training : pruning, lambda figés, réentraînement des seuls phi, puis prédiction
python scripts/prune.py runs/<run> --mode post --epochs 50

# les deux, sur plusieurs runs (graines) : médiane et bande 5 %-95 % par p
python scripts/prune.py runs/cifar10_spectral_resnet20_* --mode both
```

Pour chaque p (par défaut 0, 0.1, ..., 1), les scores |lambda_in| en deçà du percentile d'ordre p
sont mis à zéro, dans chaque couche où lambda_in est entraîné ; chaque p repart du modèle entraîné.
Trois méthodes (`--method`) :

- `gradient` : filtre par filtre, percentile sur tous les |w| du filtre (tous canaux et positions).
  Chaque poids part séparément : un pixel peut garder une partie de ses canaux.
- `element` (défaut) : filtre par filtre, score d'un pixel = somme des |w| sur les canaux ; un pixel
  en deçà du percentile est retiré pour tous ses canaux (RGB nul), pour ce filtre.
- `mixte` : comme `element`, mais le score d'un pixel est sommé sur tous les filtres ; un pixel en
  deçà est retiré pour tous les filtres et tous les canaux.

Options principales :

| option | valeurs | rôle |
|---|---|---|
| `--mode` | `pre`, `post`, `both` | pré-training, post-training, ou les deux avec les mêmes masques |
| `--p` | fractions | ordres p testés |
| `--layers` | `trained`, `*`, `0`, `1-5`, `0,3` | couches élaguées (indices comme dans spectral_config) |
| `--method` | `gradient`, `element`, `mixte` | voir ci-dessus |
| `--criterion` | `percentile`, `rank` | scores < percentile d'ordre p, ou exactement round(p·n) retirés |
| `--param` | `lambda_in`, `lambda_out`, `alpha` | poids élagué (voir ci-dessous) |
| `--scope` | `layer`, `global` | chaque couche perd p, ou un seul seuil pour toutes les couches |
| `--train` | `phi`, `non_spectral` | post : seuls les phi, ou phi + BatchNorm + tête |
| `--epochs`, `--lr`, `--repeats` | | post : 50 epochs, lr du run, réentraînements par p |

**Autres couches, autres poids, pruning global.**

```bash
python scripts/prune.py runs/<run> --layers trained                 # toutes les couches où lambda_in est entraîné
python scripts/prune.py runs/<run> --layers trained --scope global  # idem, un seul seuil pour toutes
python scripts/prune.py runs/<run> --param alpha --layers 1-5       # alpha des couches 1 à 5
python scripts/prune.py runs/<run> --param lambda_out --layers "*"  # lambda_out de toutes les couches
```

- `--layers trained` (défaut) prend les couches où le poids `--param` est entraîné. Pour élaguer
  plusieurs couches, il faut donc les entraîner (configuration spectrale, ex. `"0-5":
  {"trainable_lambda_in": true}`). Des indices (`"*"`, `1-5`) prennent aussi des couches où le poids
  est figé, mais toutes ses valeurs sont égales et le classement est alors arbitraire (un
  avertissement le dit).
- `--scope layer` (défaut) : chaque couche perd la fraction p. `--scope global` : les scores de
  toutes les couches sont classés ensemble, sans seuil par filtre ni par couche. Les couches
  importantes perdent moins que p, les autres plus. Pour element et mixte, le score est une
  moyenne et non une somme, pour comparer des couches de tailles différentes. La colonne
  `pruned_per_layer` de `results.csv` donne la fraction retirée dans chaque couche.
  Le pruning global refuse les couches où le poids n'est pas entraîné : leurs valeurs constantes
  ne sont pas des scores, et le seuil commun viderait les couches entraînées. `--allow_frozen`
  passe outre.
- Effet d'une valeur mise à zéro, dans W = alpha·phi·(lambda_in − lambda_out) :
  - `lambda_in` retire une entrée du filtre ;
  - `alpha` retire la contribution d'un canal à une sortie ;
  - `lambda_out` retire seulement la modulation de sortie, car 0 est sa valeur neutre : le noyau
    redevient phi·lambda_in à cette position.
  Pour `alpha` et `lambda_out`, les positions classées sont les positions de sortie (gradient,
  element, mixte s'appliquent de la même façon).
- `scripts/paper.py` ne lit que les dossiers `--param lambda_in --scope layer`.

Sorties dans `runs_pruning/<dataset>_<arch>_<mode>_<date>/` : `results.csv` (une ligne par run,
mode, p et répétition), `summary.csv` (médiane, quantiles 5 % et 95 % par mode et p),
les masques de chaque p et l'historique de chaque réentraînement.
`--resume <dossier>` reprend un pruning interrompu.

Plusieurs GPU : `--gpus 0 1` lance un processus par GPU sur le même dossier ; les couples
(run, p, répétition) sont répartis entre eux, chacun écrit `results_part<k>.csv` et son journal
`log_gpu<k>.txt`, et le résumé est fait sur l'ensemble à la fin.

```bash
python scripts/prune.py runs/cifar10_5seeds/seed* --mode post --gpus 0 1
```

Vérifications avant le calcul : les runs donnés ensemble doivent être comparables (même dataset,
forme d'entrée, architecture, largeur et configuration spectrale), sinon le script s'arrête au
lieu de mélanger leurs résultats dans la médiane (`--allow_mixed` pour passer outre). Si
`lambda_out` est entraîné là où `lambda_in` l'est, un avertissement le signale : la précision à
p = 1 ne tombera pas au hasard (W = −alpha·phi·lambda_out reste).

### 3. Figures

Les scripts enregistrent les données ; les figures se font à part avec `scripts/plot.py`, sans
recalcul. Style Nature Communications : pas de titre, axes en anglais, 7 pt, une colonne (89 mm),
couleurs orange, bleu puis vert, export PDF (vectoriel) et PNG 600 dpi.

```bash
python scripts/plot.py pruning runs_pruning/<dossier>                       # pre et post selon p
python scripts/plot.py pruning runs_pruning/A runs_pruning/B runs_pruning/C --modes post \
       --labels Gradient Element Mixed --chance 0.1 --out figures/methods   # comparer des méthodes
python scripts/plot.py history runs/cifar10_5seeds/seed*                    # entraînement (plusieurs runs : médiane + bande)
python scripts/plot.py masks runs_pruning/<dossier> --p 0.2 0.5 0.8         # positions gardées
python scripts/plot.py masks runs_pruning/<dossier> --layer 3 --filters 0 1 # couche 3, filtres 0 et 1
python scripts/plot.py layers runs_pruning/<dossier> --p 0.5 0.8            # part retirée par couche (--scope global)
python scripts/plot.py filters runs_pruning/<dossier> --layer 3 --filters 0 1 2 --p 0.5 0.8 --example 4
```

- `masks` : n'importe quelle couche élaguée (`--layer`, nom ou indice de convolution), moyenne sur
  les filtres ou une ligne par filtre (`--filters`). Pour `lambda_out` et `alpha`, la carte montre
  les positions de sortie.
- `layers` : fraction retirée dans chaque couche selon p, médiane sur les runs. En pointillés, la
  fraction p visée.
- `filters` : ce que voit le filtre f de la couche k. C'est l'entrée de la couche pour un exemple
  du test, multipliée par le masque du filtre (lambda_in). Sur la première couche, c'est l'image :
  un pixel retiré prend la couleur moyenne du dataset. Sur les autres couches, c'est la carte
  d'activation d'entrée, en moyenne sur les canaux du filtre (`--channel c` pour un canal). C'est
  la seule figure qui charge le modèle du run.

`scripts/prune.py` enregistre la géométrie des couches élaguées dans `<run>/masks/layers.json`. Pour un
dossier fait avant cette version, seules les couches à lambda_in entraîné peuvent être tracées.

Tout se règle en option : `--xlabel`, `--ylabel`, `--labels`, `--colors`, `--width_mm` (183 =
deux colonnes), `--height_mm`, `--font`, `--font_size`, `--line_width`, `--no_markers`,
`--legend`, `--xlim`, `--ylim`, `--stat`, `--band`, `--individual`, `--formats`, `--dpi`, `--out`
(`python scripts/plot.py pruning -h`). Sans `--out`, la figure va dans `<dossier>/figures/`.

### Figures et table de l'article

`scripts/paper.py` retrouve seul, dans `runs/` et `runs_pruning/`, le groupe de runs de chaque
dataset et ses dossiers de pruning (pre des trois méthodes, post), puis écrit dans `paper_figures/` :

| Fichier | Contenu |
|---|---|
| `importance_<dataset>`, `importance_all` | carte d'importance des pixels : médiane sur les runs de la moyenne de \|lambda_in\| sur tous les filtres et canaux |
| `masks_<dataset>` | dégradation du masque selon p (lignes = méthodes, colonnes = p) |
| `data_<dataset>_example<i>` | effet sur des exemples du test (un pixel retiré prend la couleur moyenne du dataset) |
| `accuracy_<dataset>`, `accuracy_all` | précision selon p : trois méthodes en pre (traits pleins), post (pointillés) |
| `table.csv`, `table.tex` | dataset, modèle, méthode, précision sans pruning, pre et post à p = 0.8, pixels utilisés |

```bash
python scripts/paper.py                                        # tout, avec runs/ et runs_pruning/
python scripts/paper.py --datasets mnist cifar10 --table_p 0.9 --p_show 0 0.5 0.8 0.95
python scripts/paper.py --only accuracy table --tag 50ep_x5    # choisir un groupe par son nom
python scripts/paper.py --random --table_random                # avec le masque de contrôle (ci-dessous)
```

**Masque de contrôle.** `scripts/prune.py --random_baseline` garde la même méthode, retire le même
nombre de poids ou de pixels, avec la même structure, mais choisis au hasard (scores uniformes
classés à la place des |lambda_in|, une graine par run, mêmes scores pour tous les p). Le dossier
s'appelle `<...>_random_<date>`. `scripts/paper.py --random` ajoute ses courbes (pointillés, mêmes
couleurs), `--table_random` une colonne « Random » à la table. Sur Slurm :
`MODE=pre RANDOM_BASELINE=1 sbatch --array=0-14 scripts/slurm/prune.sh`.

Les masques sont recalculés depuis les `lambda_in` des runs avec la fonction de `scripts/prune.py` et
ses réglages : ce sont les mêmes masques. Aucun modèle n'est évalué ; les précisions sont relues dans les
`results*.csv` de `scripts/prune.py` (pas besoin de `--finish` ni de `summary.csv`). Tout se règle en option
(`python scripts/paper.py -h`) : noms (`--dataset_labels`, `--method_labels`, `--model_label`,
`--pre_label`, `--post_label`), style, table (`--table_scale`, `--table_band`, `--table_caption`).

### 4. Série complète

`scripts/serie.sh` enchaîne tout (entraînement de N graines, pruning pré et post, figures) et
reprend là où il s'est arrêté si on le relance. Les réglages se changent par variables :

```bash
bash scripts/serie.sh                                         # cifar10, 5 runs, 20 epochs
DATASET=mnist N_RUNS=3 EPOCHS=30 LR=0.05 bash scripts/serie.sh
GPUS="0 1" bash scripts/serie.sh                              # pruning sur deux GPU
```

### 5. Analyser

`notebooks/analyse_lambda_in.ipynb` (à lancer depuis `notebooks/`) : version visuelle de
`scripts/prune.py --mode pre`, avec les mêmes fonctions de `specprune`. Donner `GROUP_DIR` (un dossier de
`runs/`) : tous les runs du groupe (graines) sont chargés. Figures (médiane et bande 5 à 95 % sur
les runs) : distribution des lambda_in (tous les filtres, et un filtre `FILTER`), carte ou profil
par position, dégradation du masque selon p pour `gradient`, `element` et `mixte`, effet sur des
exemples du dataset, précision selon p des trois méthodes sur une même figure. Enregistrées en PDF
et PNG 600 dpi dans `<groupe>/analyse_lambda_in/<couche>/`, avec `results.csv` et `summary.csv`.

## Configuration spectrale

Les convolutions sont numérotées dans l'ordre de construction (0 = première couche). Une règle
s'applique par défaut (`default`), à toutes (`"*"`), à une couche (`"0"`) ou à un intervalle
(`"1-5"`) :

```yaml
# configs/spectral/default.yaml (--spectral_config default)
default:
  trainable_phi: true
  trainable_lambda_in: false
  trainable_lambda_out: false
  trainable_alpha: false
layers:
  "0":
    trainable_lambda_in: true
    lambda_in_l1: 1.0e-2
```

`--spectral_config` prend un chemin ou un nom de `configs/spectral/` (`default`, `classique`,
`all_spectral`) ; l'ancien nom `configs/spectral_config.json` mène encore à `default`. Le run en
garde une copie JSON (`spectral_config.json`), relue au rechargement.

Un poids non entraîné garde sa valeur neutre (lambda_in = 1, lambda_out = 0, alpha = 1) : la
couche est alors exactement une convolution classique.

## Réutiliser un run en Python

```python
from specprune.runs import load_run, load_run_data
from specprune.prune import prune_spectral

agent, config = load_run("runs/<run>")          # modèle reconstruit + poids du run
train, val, test, info = load_run_data(config)  # mêmes données, même normalisation
report = prune_spectral(agent, p=0.5, method="element")  # pruning en place, masques dans report.masks
probs = agent.predict(test[0])
```

Ajouter une méthode de pruning : elle se décrit par les axes réunis en un score (0 = filtres,
1 = canaux) et par un seuil par filtre ou par couche ; elle est alors acceptée partout
(`compute_masks`, `scripts/prune.py --method`, scope layer et global).

```python
from specprune.prune import register_method
register_method("canal", axes=(0,), per_filter=False, doc="(canal, pixel) commun à tous les filtres")
```

Une configuration de pruning se relit avec `PruneConfig.from_dict(json.load(f)["args"])`
(`specprune/prune/config.py`) : les options absentes d'un ancien dossier prennent leur valeur par défaut.

Le modèle est reconstruit depuis `config.json` puis ses poids sont rechargés : c'est plus sûr
qu'un fichier `.keras`, qui dépendrait de la configuration spectrale active au chargement.

## Vitesse et mémoire

Une couche dont lambda_in, lambda_out et alpha sont figés à (1, 0, 1) est exactement une
convolution classique : elle est calculée avec `tf.nn.conv2d` (ou `conv1d`, `depthwise_conv2d`)
au lieu de la formulation spectrale (`specprune/layers/fast.py`). Avec `configs/spectral/default.yaml`,
c'est le cas de 20 couches sur 21 dans ResNet-20. Les résultats sont les mêmes (sorties et
gradients vérifiés par les tests), et sur CPU un pas d'entraînement est environ 5 fois plus rapide
pour ResNet-20 sur des images 32x32 (1 382 ms -> 281 ms au batch 128), 8 fois pour MobileNetV2.
La mémoire des couches spectrales passe d'environ 1 Gio à 120 Mio (ResNet-20, cifar10, batch 128).
Les runs déjà enregistrés en profitent aussi (pruning, notebook).

Une couche spectrale garde, pour la rétropropagation, les fenêtres de son entrée `X_win`
(B, O, K, C), soit K fois son entrée. `scripts/bench.py` donne le détail par couche (colonne
`calcul` : spectral ou conv) et, sur GPU, le pic mesuré selon le batch :

```bash
python scripts/bench.py --dataset cifar10 --arch spectral_resnet20 --batch_size 64 128 256
```

## Cluster (Slurm) et calcul en parallèle

Une série complète (plusieurs datasets, N graines, pruning pré et post) se décrit dans un fichier
YAML (`configs/experiments/<nom>.yaml`), puis `scripts/plan.py` la découpe en tâches indépendantes, en quatre étapes :

| étape | une tâche par | GPU |
|---|---|---|
| train | (dataset, graine) | oui |
| prepare | (dataset, pruning) : crée le dossier du pruning | non |
| prune | pré : (dataset, pruning, run) ; post : (dataset, pruning, run, p, répétition) | oui |
| finish | dataset : résumés et figures | non |

Avec une section `tune:` dans le fichier (exemple dans `configs/experiments/serie1.yaml` :
`config`, `n_workers`, `n_trials`, `epochs`), deux étapes passent avant : `tune`, une tâche GPU par
(dataset, worker), puis `tune_export`, une tâche par dataset qui écrit `tuned_params.yaml`. Les tâches
`train` prennent alors `--model_tuner` et ne reçoivent plus de la section `train` que les options
non tunées (epochs, arch...). `serie1.yaml` le fait par défaut : tous les datasets sont tunés en
parallèle (2 workers chacun), et un modèle déjà tuné n'est pas recherché à nouveau.

Sur Lyra, tout en un seul sbatch (plan, datasets, étapes chaînées, puis figures de l'article) :

```bash
sbatch scripts/slurm/serie.sh                           # serie1 ; sbatch scripts/slurm/serie.sh <autre série>
```

Ou étape par étape :

```bash
python scripts/plan.py serie1                           # configs/experiments/serie1.yaml -> jobs/serie1/
bash jobs/serie1/prefetch.sh                            # télécharge les datasets (nœud de connexion)
sbatch jobs/serie1/soumission.sh                        # soumet les 4 étapes, chaînées (afterok)
bash jobs/serie1/run_local.sh 2                         # ou : sur ta machine, 2 tâches à la fois
```

Exemple : 3 datasets x 5 graines = 15 tâches d'entraînement en même temps ; le post-training de
5 runs x 11 valeurs de p = 55 réentraînements en même temps par dataset. Chaque étape est un
tableau de tâches Slurm (`--array`) ; une tâche relancée reprend là où elle s'était arrêtée.
`"per_gpu": 2` (ou plus) dans `slurm` place plusieurs tâches sur un même GPU, utile pour les
petits modèles (une RTX 6000 Ada de Lyra a 48 Go). Les lignes `setup` du fichier (modules,
environnement Python) sont à adapter au cluster ; les journaux vont dans `jobs/<nom>/logs/`.

Sur Lyra (CECI) : Slurm, file `batch`, un GPU par nœud (`--gres=gpu:1`), 5 jours au plus par
job ; mettre `out_dir` et `pruning_dir` sous `$GLOBALSCRATCH` dans le fichier pour les gros volumes.
Sur Lyra, pas d'environnement virtuel : les modules du cluster suffisent (testés) :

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

Les scripts générés et ceux de `scripts/slurm/` chargent ces mêmes modules (lignes `setup` de la série).

Ou, sans plan, trois scripts Slurm à éditer directement (grille en tête de chaque script,
`--array` à mettre à jour), à lancer depuis `models_spectral/` l'un après l'autre :

```bash
jid=$(sbatch --parsable scripts/slurm/tune.sh)                 # facultatif : dataset x worker
sbatch --dependency=afterok:$jid scripts/slurm/train.sh        # avec MODEL_TUNER=1 dans train.sh
sbatch scripts/slurm/train.sh                                  # dataset x graine
sbatch scripts/slurm/prune.sh                                  # post (element) : dataset x run x p
MODE=pre sbatch --array=0-14 scripts/slurm/prune.sh            # pre, les 3 méthodes : dataset x run
sbatch scripts/slurm/finish.sh                                 # résumés et figures (sans GPU)
```

`MODE` et `METHOD` (`gradient`, `element`, `mixte` ou `all`) se donnent à la soumission ; en pre,
`all` est le défaut (les trois méthodes dans la même tâche). Si `--array` ne correspond pas à la
grille, les tâches s'arrêtent avec la commande à lancer. `finish.sh` trace, pour chaque méthode,
pre et post sur une même figure, et pour chaque mode les méthodes sur une même figure
(`runs_pruning/figures/<groupe>_pre_methods`).

Le code tourne avec TensorFlow 2.15 (Keras 2, module de Lyra) comme avec TensorFlow 2.21
(Keras 3) : les poids d'un run se relisent d'une version à l'autre (testé dans les deux sens).
Le code propre à Keras 2 est regroupé dans `specprune/compat.py`, qui dit quoi supprimer le jour
où Lyra passe à TensorFlow 2.16 ou plus.

Les mêmes découpages s'utilisent à la main :

```bash
python scripts/train.py --dataset cifar10 --n_runs 5 --run_name c10 --shard 0/5   # graine 42 seulement
python scripts/prune.py runs/c10/seed* --mode post --name c10_post --prepare             # crée le dossier
python scripts/prune.py --resume runs_pruning/c10_post --shard 3/55                      # une part du travail
python scripts/prune.py --resume runs_pruning/c10_post --finish                          # résumé
```

## Tests

```bash
pip install pytest
pytest                      # couches, modèles, pruning, chaîne complète sur données synthétiques (CPU, ~5 min)
pytest tests/test_models.py -m slow     # en plus : tous les modèles, toutes les formes d'entrée
```

La chaîne complète (`tests/test_pipeline.py`) entraîne deux graines sur des images et sur des
signaux synthétiques, coupe un run puis le reprend, fait le pruning pré et post, vérifie que le
travail réparti en deux parties (comme `--gpus`) donne les mêmes résultats, refuse des runs non
comparables, puis produit les trois figures. `tests/test_data.py` vérifie que la lecture en flux
(`--stream`) donne les mêmes données que le chargement en mémoire, et entraîne puis élague un run
en flux. `tests/test_paper.py` vérifie `scripts/paper.py`
sur des dossiers construits à la main : nombres de pixels de la table (comparés à des valeurs
calculées à la main), précisions, colonne du masque de contrôle et fichiers produits.

Intégration continue : `.github/workflows/tests.yml` lance `pytest` à chaque push sur GitHub, sous
TensorFlow 2.15 (comme Lyra) et 2.21.

## Messages des scripts

Les scripts écrivent leurs messages avec `logging` (logger `specprune`), sur la sortie standard
comme avant. `SPECPRUNE_LOG_LEVEL=WARNING` ne garde que les avertissements ;
`SPECPRUNE_LOG_TIME=1` (ou `0`) force l'heure devant chaque ligne, qui est ajoutée par défaut
dans une tâche Slurm.

## Format des dossiers

`config.json` porte un numéro `format_version` (2 actuellement ; absent = 1). Les dossiers de
la version 1 restent lisibles ; un dossier écrit par une version plus récente du code est refusé
avec un message clair plutôt que mal interprété.

## Langue

Documentation, messages et options sont en français ; les figures sont en anglais. Le code des
couches (`specprune/layers/`) garde ses docstrings d'origine en anglais.
