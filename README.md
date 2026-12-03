# WavT: Wavelet-Aware Transformer for Well Log Data Imputation

> Repository with the code for the paper **WavT: Wavelet-Aware Transformer with Adaptive Frequency Gating for well logs imputation** (Junhao Bi, Guangzhi Liao, Rongbo Shao, Jun Zhou, Juan Zhang, Lizhi Xiao)

Well log curves are frequently incomplete due to tool failures, borehole irregularities and acquisition costs, and these gaps degrade every downstream task (petrophysical interpretation, lithology classification, reservoir modelling). WavT is a wavelet-aware Transformer that combines a multi-scale convolutional stem, a Haar-wavelet pyramid and rotary-position self-attention to impute missing log values while preserving the observed ones untouched.

The code is built on PyTorch and PyPOTS, and keeps the experiment protocol of the well log imputation benchmark (*Imputation in well log data: A benchmark for machine learning methods*, Gama et al., 2025) so that WavT can be compared against the baselines under the exact same folds, masks and metrics.

> **Note on the code base.** The project architecture of this repository is adapted from the benchmark paper *Imputation in well log data: A benchmark for machine learning methods* (Gama et al., *Computers & Geosciences*, 2025). Its layout is followed here as well: `data/` for the sequence/mask handling, a `Factory` in `models/__init__.py` that instantiates every method behind a common `fit` / `predict` interface, and `main.py` + `cfg.py` as the driver that runs the folds and writes the results. WavT is contributed as an additional method inside that framework — the data pipeline, the baseline implementations and the evaluation protocol are inherited from it, not re-invented.

## Model overview

`models/wavt.py` implements the full architecture:

- **Gated multi-scale conv stem** — three depth-wise convolutions (kernels 3 / 7 / 15) on the concatenation of the observed values and the missing mask, fused by a point-wise convolution, then modulated by a sigmoid gate and a learnable per-channel scale `gamma`.
- **Haar wavelet pyramid (`WaveletIDWTPyramid`)** — two levels of DWT/IDWT (`DWT1D`/`IDWT1D`), learnable convolutions on each of the four bands, re-assembled back to the original resolution and projected to the model width.
- **Transformer blocks with RoPE** — pre-LayerNorm blocks, multi-head self-attention with rotary positional embeddings (`MultiheadAttentionWithRoPE`), a `MixFFN` (gated linear unit with a depth-wise convolution between the two branches) and stochastic depth.
- **Output refinement** — a gated depth-wise refinement head plus a learnable shortcut, and a final re-injection of the observed values: `out = missing_mask * x_input + (1 - missing_mask) * out`.
- **Training recipe** — Smooth-L1 loss with an adaptive weighting between the reconstruction and the imputation term (weighted by the missing ratio of each sample), automatic mixed precision, gradient clipping, an exponential moving average of the weights used for validation/testing, and a cosine-annealing schedule with warm restarts (`T_0=20`, `T_mult=2`).
- **Mask regularization during training** — a fraction (`mask_reg_prob=0.15`) of the observed values is randomly dropped at each iteration so that the network never sees a fully dense input.

## Requirements

- Python ≥ 3.10 (the code uses PEP 604 annotations such as `int | None`)
- `torch`, `pypots`
- `numpy`, `scipy`, `scikit-learn`, `matplotlib`
- `psutil` (only for the benchmark example)

```bash
pip install torch pypots numpy scipy scikit-learn matplotlib psutil
```

The code was written against PyPOTS ≥ 0.4 but keeps compatibility shims for older releases (`cal_mae`/`calc_mae` renames, the `training_loss` / `validation_metric` arguments of `BaseNNImputer`, `LOCF(first_step_imputation=...)`, `ImputeFormer` availability). With a PyPOTS version in which `pypots.imputation.ImputeFormer` does not exist, the `imputeformer` model is simply unavailable — every other model still runs.

## Quick test

Before launching a full five-fold run, verify that the environment is set up correctly. The test uses synthetic data and needs no download:

```bash
python examples/quick_test.py --data-only    # NumPy only: checks the data and mask pipeline
python examples/quick_test.py --epochs 1     # requires torch + pypots; runs on CPU in seconds
```

The script builds 64 synthetic 256-sample windows, introduces artificial gaps with the same `mask_X` used by the experiments, fits a one-block WavT (`d_model=32`) for one epoch and prints the MAE on the artificially masked positions. A successful run ends with `QUICK TEST PASSED` (`DATA CHECK PASSED` in `--data-only` mode). `--n-samples` overrides the sample count.

### Benchmarking the models

`examples/benchmark_models.py` measures the per-epoch training time, peak memory
and parameter/state-dict size of every imputation model in `models.Factory`. Each
model is fitted once on a small subset before timing (warmup), then timed over
`--repeats` epochs; results are printed as a table and saved to CSV/JSON.

```bash
# quick run: first 512 windows, 1 measured epoch, CPU
python examples/benchmark_models.py --models wavt --n-train 512 --repeats 1 --device cpu

# all default models, with FLOPs and a JSON report
python examples/benchmark_models.py --models saits wavt unet --flops --n-train 256 \
                                    --json benchmark_results.json
```

`--dataset_dir` defaults to `preprocessed_data`, the output of the preprocessing step below; use `--dataset_dir /path/to/your/preprocessed_data` if you wrote the folds elsewhere. The
`rf`/`xgboost`/`svm` baselines train one estimator per curve over every sample
and are slow — request them explicitly and only with a small `--n-train`.

## Data and preprocessing

Two public datasets are used: **GeoLink** and **Taranaki**. Both are used with
the same four log curves — GR, RHOB, NPHI and DTC. The raw well logs are **not**
redistributed in this repository; download them from their original sources
and run the preprocessing script yourself:

- **GeoLink** (Norwegian offshore, 223 wells, 36 lithology classes) —
  <https://www.geolink-s2.com/> (online database; licence NOLD 2.0). Export the
  wells you need as `.las` files.
- **Taranaki Basin** (New Zealand, 407 wells) —
  <https://doi.org/10.5281/zenodo.3832954> (licence CDLA-Sharing-1.0).
  Download `taranaki-basin-curated-well-logs.tar.gz` and unpack it.

The preprocessing follows the protocol of *Imputation in well log data: A
benchmark for machine learning methods* (Gama et al., 2025). Wells missing any
of the selected curves are dropped; the remaining wells are randomly split
into five groups for five-fold cross-validation. Each curve is clipped to the
1st–99th percentile range and Z-score normalized, then each well is cut into
non-overlapping 256-sample windows (shorter tails discarded), producing 4,923
GeoLink and 7,126 Taranaki segments.

The script lives in `preprocessing/preprocessing.py` (with its `args.py`). It
reads `.las` files from a folder, applies the steps above and writes the fold
`.npy`/`.json` files to `--output_dir`. It needs a few extra packages beyond
the training requirements:

```bash
pip install pandas lasio missingno tqdm joblib
```

```bash
# GeoLink: point --dataset_dir at the folder containing the exported .las files
python preprocessing/preprocessing.py --dataset_name geolink \
       --dataset_dir /path/to/geolink --use_las --las_folder . \
       --logs GR DTC RHOB NPHI --n_folds 5 --slice_size 256 --slice_stride 256 \
       --output_dir preprocessed_data

# Taranaki: same command, different dataset name and source folder
python preprocessing/preprocessing.py --dataset_name taranaki \
       --dataset_dir /path/to/taranaki --use_las --las_folder . \
       --logs GR DTC RHOB NPHI --n_folds 5 --slice_size 256 --slice_stride 256 \
       --output_dir preprocessed_data
```

Set `--las_folder` to the subfolder of `--dataset_dir` that holds the `.las`
files (use `.` if they are directly in `--dataset_dir`). The output directory
contains, for each fold `k`, `*_fold_k_well_log_sliced_train.npy`,
`*_fold_k_well_log_sliced_val.npy` and their metadata JSON files — exactly the
layout expected below.

## Training and evaluation

```bash
python main.py --model wavt --dataset_name geolink \
               --dataset_dir preprocessed_data \
               --n_folds 5 --logs GR DTC RHOB NPHI --epochs 500 --patience 100 --batch_size 32 --lr 1e-3
```

The script loops over the five folds, fits a fresh WavT per fold on the corrupted training partition, keeps the checkpoint with the lowest validation error on the randomly-masked validation partition, and then scores that checkpoint on the (held-out) validation partition under every requested missing pattern. By default both training and evaluation use `single`, `block` (block lengths 20 and 100) and `profile` gaps; the all-curves `block_all` pattern is not used. Training is followed immediately by this evaluation, so a single command produces both halves. Note that the dataset is not included in this repository — run the preprocessing above first; `--dataset_dir` must point to its output (`preprocessed_data` by default), and the script exits if the path does not exist.

For Taranaki use the same four curves:

```bash
python main.py --model wavt --dataset_name taranaki \
               --dataset_dir preprocessed_data \
               --n_folds 5 --logs GR DTC RHOB NPHI --epochs 500 --patience 100
```
