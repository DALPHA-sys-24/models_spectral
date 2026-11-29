"""
Chargement des datasets (images ou signaux) pour les commandes train, prune, plot, paper et les notebooks.

Datasets disponibles (--dataset ; registre : data/registry.py, sources : data/sources.py) :
    cifar10, cifar100, mnist, fashion_mnist   via tf.keras.datasets (téléchargés au 1er appel)
    tfds:<nom>        tout dataset image de tensorflow_datasets (ex. tfds:svhn_cropped) ;
                      nécessite `pip install tensorflow-datasets`
    npz               fichier .npz (--data_path) contenant x_train, y_train, x_test, y_test :
                      images (N, H, W) ou (N, H, W, C), ou signaux (N, T) ou (N, T, C)
    folder            dossier (--data_path) avec train/<classe>/*.png et test/<classe>/*.png

Signaux (téléchargés au 1er appel dans ~/.keras/datasets/, puis relus depuis ce cache) :
    mnist1d           MNIST-1D (Greydanus 2020) : 4000 + 1000 signaux de longueur 40, 10 classes
    ucr:<Nom>         un dataset de l'archive UCR/UEA (timeseriesclassification.com), ex.
                      ucr:GunPoint, ucr:ECG200, ucr:FordA (univarié), ucr:BasicMotions (multivarié)
    Sans accès internet : télécharger le fichier à la main et le donner avec --data_path
    (mnist1d_data.pkl pour mnist1d ; dossier ou .zip contenant <Nom>_TRAIN.ts et <Nom>_TEST.ts,
    ou .txt / .tsv, pour ucr:<Nom>).

Modalité (--modality) : "image" ou "signal". "auto" : signal pour mnist1d et ucr:<Nom> ; pour un
.npz, signal si x est en (N, T), image sinon ; un .npz de signaux multicanaux (N, T, C) doit donc
être chargé avec --modality signal (sans quoi il serait lu comme des images (N, H, W)).

Les données sont rendues en float32, (N, H, W, C) pour des images et (N, T, C) pour des signaux,
normalisées par canal avec la moyenne et l'écart-type du jeu d'entraînement ; ces valeurs sont
renvoyées pour être enregistrées. Les images en entiers 0-255 sont d'abord ramenées dans [0, 1] ;
les signaux ne sont pas mis à l'échelle avant la normalisation. Les étiquettes qui ne sont pas
0..K-1 (ex. 1/2 ou -1/1) sont renumérotées, leurs valeurs d'origine deviennent les noms de classes.

Lecture en flux (stream=True, scripts/train.py --stream ; --dataset folder seulement) : les
images restent sur le disque et sont lues, décodées et normalisées par lot pendant l'entraînement
(tf.data), au lieu d'être toutes chargées en mémoire. x_train, x_test sont alors des ImageFiles,
qui se comportent comme des tableaux pour len(), x[i] (une image décodée), x[:n] et x[indices]
(sous-ensembles). Moyenne et écart-type sont calculés sur au plus STREAM_STATS_SAMPLES images du
train tirées avec la graine (exacts en dessous) : un rechargement retrouve les mêmes valeurs.

Augmentation : crop = décalage aléatoire (padding de crop_pad par réflexion puis découpe à la
taille d'origine, en espace pour une image, dans le temps pour un signal), flip = symétrie
horizontale (images seulement). auto : crop seul pour MNIST et les signaux, crop_flip sinon.
"""
from .loader import DatasetInfo, load_dataset, make_tf_datasets
from .registry import DatasetSource, Loaded, available_datasets, get_source, register_dataset
from .stream import STREAM_STATS_SAMPLES, ImageFiles, tf_slices
from . import sources  # noqa: F401  (enregistre les sources livrées)

__all__ = ["DatasetInfo", "load_dataset", "make_tf_datasets", "DatasetSource", "Loaded", "available_datasets",
           "get_source", "register_dataset", "STREAM_STATS_SAMPLES", "ImageFiles", "tf_slices"]
