# specprune — Convolution Neural Networks in the Spectral Domain

Code for **spectral convolutional neural networks**, in which every convolution is rewritten as a
matrix product whose kernel carries trainable spectral parameters, and for **input-space
dimensionality reduction** by pruning these parameters.

> J. Ketcha, L. Giambagli, D. Fanelli, T. Carletti.
> *Convolution Neural Networks in the Spectral Domain.*
> Machine Learning, Optimization, and Data Science (LOD), Springer Nature Switzerland, 2026, pp. 315–328.
> [doi:10.1007/978-3-032-21477-5_21](https://doi.org/10.1007/978-3-032-21477-5_21)

## The spectral convolution

For a filter *f* and an input channel *c*, the kernel of a spectral convolution reads

$$
\mathbf{K}_{f,c} = \Phi_{f,c} \odot \left(\mathbf{1}_O\,{\boldsymbol\lambda^{\mathrm{in}}_{f,c}}^{\top} - \boldsymbol\lambda^{\mathrm{out}}_{f,c}\,\mathbf{1}_L^{\top}\right),
\qquad
\mathbf{y}_f = \sum_{c} \boldsymbol\alpha_{f,c} \odot \left(\mathbf{K}_{f,c}\,\mathbf{x}_c\right),
$$

where $\Phi$ holds the shared convolution weights, $L$ and $O$ are the input and output sizes,
and the spectral parameters are

| Parameter | Shape | Role | Neutral value |
|---|---|---|---|
| $\lambda^{\mathrm{in}}$ | (F, C, L) | weights each **input** position (pixel, time step) | 1 |
| $\lambda^{\mathrm{out}}$ | (F, C, O) | modulates each **output** position | 0 |
| $\alpha$ | (F, C, O) | aggregates the channels at each output position | 1 |

With the neutral values, the layer is exactly a classical convolution. Training $\lambda^{\mathrm{in}}$
with an $\ell_1$ penalty yields an importance score for every pixel. Pruning the smallest scores
then keeps only the parts of the image the network needs.

<p align="center">
  <img src="docs/images/filters_mnist.png" width="560" alt="Input seen by two filters of the first layer after pruning a fraction p of lambda_in">
</p>
<p align="center"><em>Input seen by two filters of the first layer of a spectral ResNet-20 trained on MNIST, after pruning a fraction p of λ<sub>in</sub> (element method). Removed pixels take the mean intensity of the dataset.</em></p>

## Features

- **Layers:** `SpecCnn2D` (images) and `SpecCnn1D` (signals) as Keras layers, with grouped and
  depthwise convolutions.
- **Models:** spectral ResNet (10 to 110 layers) and MobileNet v1 / v2. A YAML file decides, layer by
  layer, which of $\Phi$, $\lambda^{\mathrm{in}}$, $\lambda^{\mathrm{out}}$, $\alpha$ are trained.
- **Data:** MNIST, Fashion-MNIST, CIFAR-10/100, any `tensorflow_datasets` image dataset, UCR/UEA
  time series, MNIST-1D, your own `.npz` files or image folders, streamed from disk with
  `--stream` when they do not fit in memory, and a registry (`register_dataset`) for new sources.
- **Pruning of order p** of $\lambda^{\mathrm{in}}$, $\lambda^{\mathrm{out}}$ or $\alpha$:
  - three methods: per weight (`gradient`), per pixel and filter (`element`), per pixel for the whole layer (`mixte`),
    and a registry (`register_method`) to add your own;
  - per layer or with one global threshold;
  - evaluated directly (pre-training) or after retraining the filters $\Phi$ (post-training);
  - a random-mask baseline.
- **Configuration:** YAML files for every command (`--config`), with the command line taking precedence.
- **Experiments at scale:** several seeds, resumable runs, multi-GPU and Slurm job arrays.
- **Publication figures:** Nature Communications style, plus the figures and LaTeX table of the paper.
- **Tests:** a `pytest` suite, run on GitHub Actions under TensorFlow 2.15 and 2.21.

## Installation

Python ≥ 3.10 and TensorFlow 2.15 – 2.21.

```bash
git clone <this repository> && cd models_spectral
pip install -r requirements/gpu.txt   # or requirements/cpu.txt
pip install -e .                      # optional: the specprune package and specprune-* commands
```

GPU (Linux, WSL2), Windows without GPU and the Lyra cluster: see [INSTALL.md](INSTALL.md).

## Quick start

```bash
# 1. Train 5 seeds of a spectral ResNet-20 on CIFAR-10 (lambda_in trained in the first layer)
python scripts/train.py --config cifar10_resnet20 --run_name c10

# (optional) Tune lr, weight decay, batch size... for this model, then train with the tuned values
python scripts/tune.py --dataset cifar10 --arch spectral_resnet20 --n_trials 30
python scripts/train.py --config cifar10_resnet20 --model_tuner --run_name c10

# 2. Prune lambda_in for p = 0, 0.1, ..., 1: direct evaluation and retraining of phi
python scripts/prune.py runs/c10/seed* --config pre_post_element --method mixte

# 3. Figures (accuracy vs p, masks, what each filter sees) and the paper's figures and table
python scripts/plot.py pruning runs_pruning/<folder>
python scripts/plot.py filters runs_pruning/<folder> --filters 0 1 2 --p 0.5 0.8
python scripts/paper.py
```

Every command is also available as `python -m specprune <command>` (`train`, `tune`, `prune`,
`plot`, `paper`, `plan`, `bench`). Options can be given on the command line or in YAML files under
`configs/<command>/`, selected with `--config` (the command line always wins).

From Python:

```python
from specprune.layers import SpecCnn2D

layer = SpecCnn2D(32, kernel_size=3, padding="same",
                  trainable_lambda_in=True, trainable_lambda_out=False, trainable_alpha=False)
```

## Repository layout

```
configs/       YAML configurations: datasets/ (per-dataset settings), spectral/ (which weights are
               trained, layer by layer), train/, tune/ (search spaces), prune/, plot/, paper/,
               experiments/ (full series for Slurm); files can inherit others with "defaults:"
scripts/       entry points: train.py tune.py prune.py plot.py paper.py plan.py bench.py, slurm/
specprune/
  layers/      SpecCnn1D, SpecCnn2D (spectral convolution, shared base, fast classical path)
  models/      spectral ResNet / MobileNet, architecture registry, per-layer spectral configuration
  data/        dataset registry and sources, streaming from disk, tf.data pipelines
  prune/       pruning methods (registry), masks, freezing for post-training, PruneConfig
  plotting/    publication figures
  training/    device, optimizers and schedules, the training loop of a run (runner)
  tuning/      hyperparameter search (Optuna or random), read back by train --model_tuner
  utils/       logging, YAML / JSON configuration files, Keras 2 compatibility
  cli/         one file per command, command registry, shared --config parser
  runs.py, checks.py
notebooks/     analysis of lambda_in
tests/         pytest suite
INSTALL.md     installation: GPU (Linux, WSL2), Windows without GPU, Lyra cluster
docs/          GUIDE.md (full user guide, in French), STRUCTURE.md (layout and naming)
```

## Documentation

The full guide, [docs/GUIDE.md](docs/GUIDE.md), covers every option, the output formats, the
spectral configuration, the Slurm workflow and the tests. It is written in French. Every script
also documents its options with `-h`.

## Tests

```bash
pip install pytest
pytest                                   # layers, models, pruning, full pipeline on synthetic data (CPU)
```

## Citation

If you use this code, please cite:

```bibtex
@InProceedings{ketcha2026spectral,
  author    = {Ketcha, Jarod and Giambagli, Lorenzo and Fanelli, Duccio and Carletti, Timoteo},
  editor    = {Nicosia, Giuseppe and Ojha, Varun and Giesselbach, Sven and Pardalos, M. Panos
               and Umeton, Renato and La Malfa, Emanuele and La Malfa, Gabriele},
  title     = {Convolution Neural Networks in the Spectral Domain},
  booktitle = {Machine Learning, Optimization, and Data Science},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  address   = {Cham},
  pages     = {315--328},
  isbn      = {978-3-032-21477-5},
  doi       = {10.1007/978-3-032-21477-5_21}
}
```

The spectral approach builds on spectral learning for fully connected networks:

```bibtex
@article{giambagli2021machine,
  author  = {Giambagli, Lorenzo and Buffoni, Lorenzo and Carletti, Timoteo and
             Nocentini, Walter and Fanelli, Duccio},
  title   = {Machine learning in spectral domain},
  journal = {Nature Communications},
  volume  = {12},
  pages   = {1330},
  year    = {2021},
  doi     = {10.1038/s41467-021-21481-0}
}
```
