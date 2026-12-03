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

Before launching a full five-fold run, verify that the environment and the shipped data are set up correctly:

```bash
python examples/quick_test.py --data-only    # NumPy only: checks the data and mask pipeline
python examples/quick_test.py --epochs 1     # requires torch + pypots; runs on CPU in seconds
```

The script takes 64 windows from fold 0 of GeoLink, introduces artificial gaps with the same `mask_X` used by the experiments, fits a one-block WavT (`d_model=32`) for one epoch and prints the MAE on the artificially masked positions. A successful run ends with `QUICK TEST PASSED` (`DATA CHECK PASSED` in `--data-only` mode). `--n-samples` and `--data-dir` override the sample count and the dataset location.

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

`--dataset_dir` defaults to the fold files shipped in this repository; use
`--dataset_name taranaki --n_features 3` for the three-curve dataset. The
`rf`/`xgboost`/`svm` baselines train one estimator per curve over every sample
and are slow — request them explicitly and only with a small `--n-train`.

## How the data is handled

Two datasets are used, GeoLink and Taranaki, and both use the same four log
curves: GR, RHOB, NPHI and DTC. Wells that lack any of the selected curves are
excluded, and the remaining wells are randomly split into five groups for
five-fold cross-validation.

Every curve is cleaned by removing outliers (values below the 1st percentile or
above the 99th percentile are discarded) and then normalized with Z-score. Each
well is then divided into continuous valid intervals and cut into
non-overlapping windows of 256 samples; shorter leftover segments are dropped.
This gives 4,923 segments for GeoLink and 7,126 for Taranaki.

Further details of the preprocessing can be found in *Imputation in well log
data: A benchmark for machine learning methods*.

## Training and evaluation

```bash
python main.py --model wavt --dataset_name geolink \
               --dataset_dir pgeoprj/godeep/dados/l2_datasets/imputation-processed-datasets \
               --n_folds 5 --logs GR DTC RHOB NPHI --epochs 500 --patience 100 --batch_size 32 --lr 1e-3
```

The script loops over the five folds, fits a fresh WavT per fold on the corrupted training partition, keeps the checkpoint with the lowest validation error on the randomly-masked validation partition, and then scores that checkpoint on the (held-out) validation partition under every requested missing pattern. Training is followed immediately by this evaluation, so a single command produces both halves. Note that `--dataset_dir` must be given explicitly: its default (`preprocessed_data`) is not shipped with the repository, and the script exits if the path does not exist.

For the Taranaki subset pass exactly three curve names, in the order they were stored:

```bash
python main.py --model wavt --dataset_name taranaki \
               --dataset_dir pgeoprj/godeep/dados/l2_datasets/imputation-processed-datasets \
               --n_folds 5 --logs GR DTC RHOB --epochs 500 --patience 100
```
