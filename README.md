# WavT: Wavelet-Aware Transformer for Well Log Data Imputation

> Repository with the code for the paper **WavT: Wavelet-Aware Transformer with Adaptive Frequency Gating for well logs imputation**
> *(Junhao Bi, Guangzhi Liao, Rongbo Shao, Jun Zhou, Juan Zhang, Lizhi Xiao)*

Well log curves are frequently incomplete due to tool failures, borehole irregularities and
acquisition costs, and these gaps degrade every downstream task (petrophysical interpretation,
lithology classification, reservoir modelling). **WavT** is a wavelet-aware Transformer that
combines a multi-scale convolutional stem, a Haar-wavelet pyramid and rotary-position
self-attention to impute missing log values while preserving the observed ones untouched.

The code is built on [PyTorch](https://pytorch.org/) and [PyPOTS](https://pypots.com/), and keeps
the experiment protocol of the well log imputation benchmark (*Imputation in well log data: A
benchmark for machine learning methods*, Gama et al., 2025) so that WavT can be compared against
the baselines under the exact same folds, masks and metrics.

## Model overview

`models/wavt.py` implements the full architecture:

- **Gated multi-scale conv stem** — three depth-wise convolutions (kernels 3 / 7 / 15) on the
  concatenation of the observed values and the missing mask, fused by a point-wise convolution,
  then modulated by a sigmoid gate and a learnable per-channel scale `gamma`.
- **Haar wavelet pyramid (`WaveletIDWTPyramid`)** — two levels of DWT/IDWT (`DWT1D`/`IDWT1D`),
  learnable convolutions on each of the four bands, re-assembled back to the original resolution
  and projected to the model width.
- **Transformer blocks with RoPE** — pre-LayerNorm blocks, multi-head self-attention with rotary
  positional embeddings (`MultiheadAttentionWithRoPE`), a `MixFFN` (gated linear unit with a
  depth-wise convolution between the two branches) and stochastic depth.
- **Output refinement** — a gated depth-wise refinement head plus a learnable shortcut, and a final
  re-injection of the observed values:
  `out = missing_mask * x_input + (1 - missing_mask) * out`.
- **Training recipe** — Smooth-L1 loss with an adaptive weighting between the reconstruction and
  the imputation term (weighted by the missing ratio of each sample), automatic mixed precision,
  gradient clipping, an exponential moving average of the weights used for validation/testing, and
  a cosine-annealing schedule with warm restarts (`T_0=20`, `T_mult=2`).
- **Mask regularization during training** — a fraction (`mask_reg_prob=0.15`) of the observed
  values is randomly dropped at each iteration so that the network never sees a fully dense input.

## Requirements

- Python ≥ 3.10 (the code uses PEP 604 annotations such as `int | None`)
- `torch`, `pypots`
- `numpy`, `scipy`, `scikit-learn`, `matplotlib`

```bash
pip install torch pypots numpy scipy scikit-learn matplotlib
```

The code was written against PyPOTS ≥ 0.4 but keeps compatibility shims for older releases
(`cal_mae`/`calc_mae` renames, the `training_loss` / `validation_metric` arguments of
`BaseNNImputer`, `LOCF(first_step_imputation=...)`, `ImputeFormer` availability). With a PyPOTS
version in which `pypots.imputation.ImputeFormer` does not exist, the `imputeformer` model is
simply unavailable — every other model still runs.

## Repository structure

- `main.py` — main script: builds the masked training/validation sets, trains one model per fold,
  evaluates it on every requested missing pattern and writes the metrics to the log.
- `cfg.py` — every command-line argument accepted by `main.py` (see [Key parameters](#key-parameters)).
- `data/`
  - `data/datasets.py` — `DatasetForImputation`, the `torch.utils.data.Dataset` used by WavT
    (returns `[idx, X, X_intact, missing_mask, indicating_mask]`, features-first).
  - `data/missing.py` — artificial missing-data generators: `mask_single`, `mask_block`,
    `mask_block_all`, `mask_profile` and the dispatcher `mask_X`.
- `models/` — one module per imputation method (PyPOTS design pattern):
  `wavt.py` (this work), `wetunet.py`, `unet.py`, `autoencoder.py`, `shallow.py`,
  `neuralnet.py` (shared training utilities) and `__init__.py` (the `Factory` that instantiates
  every model with its hyper-parameters).
- `utils/metrics.py` — `cal_r2` and `cal_cc`, the two metrics not provided by PyPOTS.
- `trained_models/` — training logs of every model/dataset run.
- `pgeoprj/godeep/dados/l2_datasets/imputation-processed-datasets/` — the preprocessed 5-fold
  datasets used in the paper (see [Datasets](#datasets)).

## Dataset folder structure

Each dataset is stored as 5 folds of 6 files, all prefixed by the dataset name:

```bash
dataset_root
├── dataset_name_fold_0_well_log_metadata_train.json       # general metadata of the training partition of fold 0
├── dataset_name_fold_0_well_log_metadata_val.json         # general metadata of the validation partition of fold 0
├── dataset_name_fold_0_well_log_slices_meta_train.json    # per-well metadata of the training partition of fold 0
├── dataset_name_fold_0_well_log_slices_meta_val.json      # per-well metadata of the validation partition of fold 0
├── dataset_name_fold_0_well_log_sliced_train.npy          # sliced logs, training partition of fold 0
├── dataset_name_fold_0_well_log_sliced_val.npy            # sliced logs, validation partition of fold 0
...
├── dataset_name_fold_k_well_log_metadata_train.json
├── dataset_name_fold_k_well_log_metadata_val.json
├── dataset_name_fold_k_well_log_slices_meta_train.json
├── dataset_name_fold_k_well_log_slices_meta_val.json
├── dataset_name_fold_k_well_log_sliced_train.npy
└── dataset_name_fold_k_well_log_sliced_val.npy
```

*`k` is the number of folds; `k=5` in our experiments.*

The `.npy` arrays have shape `[n_sequences, slice_len, n_features]` (`float64`). In the datasets
shipped with this repository, `slice_len = 256`, the GeoLink slices carry 4 curves
(`GR DTC RHOB NPHI`) and the Taranaki slices carry 3 curves. The order of `--logs` **must** match
the order of the curves stored in the arrays.

## Getting started

The preprocessed GeoLink / Taranaki folds are already included, so WavT can be trained directly:

```bash
# WavT on the 5 folds of GeoLink, with the four default log curves
python main.py --model wavt \
               --dataset_name geolink \
               --dataset_dir pgeoprj/godeep/dados/l2_datasets/imputation-processed-datasets \
               --n_folds 5 --logs GR DTC RHOB NPHI
```

```bash
# Taranaki: the arrays shipped here hold 3 curves, so exactly 3 names must be given,
# in the order the curves were stored (the names are only used for logging and --profiles)
python main.py --model wavt \
               --dataset_name taranaki \
               --dataset_dir pgeoprj/godeep/dados/l2_datasets/imputation-processed-datasets \
               --n_folds 5 --logs GR DTC RHOB
```

```bash
# A baseline, for comparison (SAITS is the strongest baseline of the benchmark)
python main.py --model saits --dataset_name geolink \
               --dataset_dir pgeoprj/godeep/dados/l2_datasets/imputation-processed-datasets \
               --n_folds 5 --logs GR DTC RHOB NPHI
```

```bash
# Evaluate only on block masks of length 100 and on a fully missing GR profile
python main.py --model wavt --dataset_name geolink \
               --dataset_dir pgeoprj/godeep/dados/l2_datasets/imputation-processed-datasets \
               --missing_pattern block profile --blocks_size 100 --profiles GR
```

Adding `--save_imputation` dumps, for the last fold, the ground truth, the masked input, the
imputation and the indicating mask of every experiment as `.npy` files under `--viz_dir`
(`viz_results` by default), which is what the plotting notebooks consume.

Training logs go to `--output_dir` (`trained_models/`), one file per model/dataset pair, e.g.
`trained_models/wavt_geolink.log`.

### Key parameters

| **Command**           | **Default**                          | **Description**                                                                                                           |
|-----------------------|--------------------------------------|---------------------------------------------------------------------------------------------------------------------------|
| `--output_dir`        | `trained_models`                     | Folder where logs and model weights are saved                                                                              |
| `--n_folds`           | `5`                                  | Number of folds the dataset was partitioned into                                                                           |
| `--seed`              | `17076`                              | Seed for every random generator                                                                                            |
| `--dataset_name`      | `geolink`                            | Dataset name (`geolink`, `taranaki`, `teapot`), used to build the `.npy` filenames                                          |
| `--dataset_dir`       | `preprocessed_data`                  | Folder containing the `.npy` files — **must exist**, the script aborts otherwise                                           |
| `--logs`              | `['GR', 'DTC', 'RHOB', 'NPHI']`      | Log curves present in the arrays, in storage order                                                                         |
| `--slice_len`         | `256`                                | Length of the sequences stored in the dataset                                                                              |
| `--epochs`            | `1000`                               | Maximum number of training epochs                                                                                          |
| `--patience`          | `1000`                               | Early-stopping patience on the validation loss                                                                              |
| `--batch_size`        | `32`                                 | Sequences per training batch                                                                                               |
| `--missing_pattern`   | `['single','block','block_all','profile']` | Missing patterns evaluated after training (see below)                                                                |
| `--n_points`          | `[1]`                                | Number of independently masked points per sequence (`single`)                                                              |
| `--blocks_size`       | `[20, 100]`                          | Block lengths to be masked (`block`, `block_all`); each value is a separate experiment                                      |
| `--profiles`          | `['RAND']`                           | Curve to mask entirely (`profile`); `RAND` masks a random curve per sequence                                               |
| `--train_patterns`    | `['single','block','profile']`       | Pool of patterns sampled during training (`rand` mode). Add `block_all` if you intend to evaluate that pattern              |
| `--save_imputation`   | `False`                              | Store the imputation results of the last fold as `.npy`                                                                     |
| `--viz_dir`           | `viz_results`                        | Where those `.npy` files are written                                                                                        |
| `--model`             | `saits`                              | Model to evaluate (see [Available models](#available-models))                                                               |
| `--lr`                | `1e-3`                               | Learning rate of the optimizer                                                                                             |
| `--optimizer`         | `adam`                               | `adam` or `adamw`                                                                                                          |

### Missing patterns

| Pattern     | What is masked                                                                 |
|-------------|--------------------------------------------------------------------------------|
| `single`    | `n_points` randomly chosen samples of one random curve                          |
| `block`     | one contiguous block of `block_size` samples of one random curve                |
| `block_all` | one contiguous block of `block_size` samples of **all** curves at once          |
| `profile`   | one whole curve (`--profiles`, or a random one per sequence when `RAND`)        |
| `rand`      | training mode: each sequence draws a pattern at random from `--train_patterns`  |

### Available models

| Name           | Description                                                                                     |
|----------------|-------------------------------------------------------------------------------------------------|
| `wavt`         | **This work** — wavelet-aware Transformer (`models/wavt.py`)                                      |
| `wetunet`      | Wavelet-enhanced Transformer U-Net with multi-attention (`models/wetunet.py`)                     |
| `unet`         | 1-D U-Net over the time axis                                                                      |
| `ae`           | Fully-connected autoencoder                                                                       |
| `locf`         | Last Observation Carried Forward (PyPOTS)                                                          |
| `saits`        | Self-Attention Imputation for Time Series (PyPOTS)                                                 |
| `transformer`  | Vanilla Transformer imputation (PyPOTS)                                                            |
| `brits`        | BRITS (PyPOTS)                                                                                     |
| `mrnn`         | M-RNN (PyPOTS)                                                                                     |
| `imputeformer` | Low-rank Transformer (PyPOTS ≥ 0.6)                                                                |
| `rf`           | Random Forest regressor (scikit-learn, per curve)                                                  |
| `xgboost`      | XGBoost regressor (per curve)                                                                      |
| `svm`          | Support Vector regressor (per curve)                                                               |

## Evaluation metrics

`MAE`, `MSE` and `RMSE` come from PyPOTS; `R²` (`cal_r2`) and `cal_cc` from `utils/metrics.py`.
Note that `cal_cc` returns the **correlation distance** `1 − r` (as computed by
`scipy.spatial.distance.correlation`), so lower is better for every metric reported.

All of them are computed **only on the artificially masked positions** (`indicating_mask`), so the
score measures how well the true values are recovered, not the fidelity of the observed ones.

## Adding a new imputation method

**1.** Create `models/mymodel.py` with a class exposing:

- `fit(train_set, val_set)`: `train_set` is a dict with `X` (sequences with artificial missing
  values), `X_intact` (the original sequences) and `indicating_mask` (=1 where the data was
  artificially removed). Train the model there.
- `predict(test_set)`: receives a dict of the same shape and returns
  `{"imputation": <ndarray [n_sequences, seq_len, n_features]>}`.

`models/wavt.py` and `models/autoencoder.py` are the two reference implementations.

**2.** In `models/__init__.py`, import your class and add an `instantiate_MYMODEL(...)` static
method to `Factory`, following the signature of the existing ones — this is where the
hyper-parameters are set.

**3.** In `cfg.py`, add `'mymodel'` to the `choices` of `--model`.

Then simply run:

```bash
python main.py --model mymodel --dataset_name geolink \
               --dataset_dir pgeoprj/godeep/dados/l2_datasets/imputation-processed-datasets \
               --n_folds 5 --logs GR DTC RHOB NPHI
```

## Datasets

The experiments use the two public well log datasets of the benchmark, already preprocessed into
5 folds of 256-sample sequences and included in this repository:

- **GeoLink** — 223 offshore wells from the Norwegian continental shelf, distributed by
  [GEOLINK](https://www.geolink-s2.com/) under the NOLD 2.0 licence; the four curves used here are
  `GR`, `DTC`, `RHOB` and `NPHI`.
- **Taranaki Basin** — 407 wells (289 onshore, 118 offshore) curated from the
  [New Zealand Petroleum & Minerals Online Exploration Database](https://geodata.nzpam.govt.nz/)
  and [Petlab](http://pet.gns.cri.nz/), under the CDLA-Sharing-1.0 licence; the preprocessed
  arrays shipped here contain 3 curves.

A third dataset, **Teapot Dome** (Rocky Mountain Oilfield Testing Center / US Department of
Energy, CC-BY 4.0), is supported by `--dataset_name teapot` but its folds are not included.

The preprocessed arrays follow the protocol of Gama et al. (2025); the original benchmark data and
preprocessing scripts are available from that project.

## Citation

If you use this code, please cite the WavT paper. The BibTeX entry will be added once the paper is
published.

## Acknowledgements

The experimental protocol, the data handling modules and the PyPOTS wrappers follow the well log
imputation benchmark of Gama et al. (2025), *Imputation in well log data: A benchmark for machine
learning methods*, Computers & Geosciences 196:105789.
