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

```bash
pip install torch pypots numpy scipy scikit-learn matplotlib
```

The code was written against PyPOTS ≥ 0.4 but keeps compatibility shims for older releases (`cal_mae`/`calc_mae` renames, the `training_loss` / `validation_metric` arguments of `BaseNNImputer`, `LOCF(first_step_imputation=...)`, `ImputeFormer` availability). With a PyPOTS version in which `pypots.imputation.ImputeFormer` does not exist, the `imputeformer` model is simply unavailable — every other model still runs.

## How the data is handled

The pipeline is intentionally split in two halves: everything that is fixed goes on disk, everything that is random is generated inside the training loop. That is what makes five folds enough to support dozens of experiments.

**1. From wells to fixed-length tensors.** Each measurement run is treated as an independent log, and a log longer than 256 samples is cut into consecutive 256-sample windows; a window is the unit the network sees. Curves are stored in a fixed order, which is the order the model expects on its input channels — `GR DTC RHOB NPHI` (four curves) for GeoLink, three curves for the Taranaki subset included here. The result of this step is one `[n_windows, 256, n_curves]` `float64` array per fold partition, plus a small JSON that records how many windows each well contributed (the first entry, `_all`, is the partition total) so that any window can be traced back to its well.

**2. Splitting by well, not by window.** Windows cut from the same log are strongly correlated, so a random window-level split would leak information between training and validation. Folds are therefore assigned at the well level: GeoLink uses 147 / 37 training / validation wells per fold (148 / 36 in the fifth), Taranaki 325 / 82 (326 / 81), and a well never appears on both sides. Five such partitions are stored, and every experiment in the paper is repeated over all five.

**3. Gaps are simulated at run time, not stored.** The arrays on disk hold only observed values. At the start of every run `data/missing.py` stamps artificial gaps onto a copy of a partition — isolated points, a contiguous block, a block across every curve, or a whole curve — and returns four aligned objects: the clean reference, the corrupted input, a mask of what is still observed, and a mask of what was just removed. The last one is the only region ever scored, because it is the only region whose truth is known. Because the gaps are drawn anew each time, the same fold can be reused for every pattern and block length without duplicating a single byte on disk.

**4. What actually reaches the network.** Gaps are never handed to the model as `NaN`. They are set to zero and accompanied by an explicit observation mask, which the convolutional stem concatenates to its input, so the network can tell "zero because missing" from "zero because measured". During training each sequence additionally draws its pattern at random from `--train_patterns`, which is how a single set of weights ends up robust to several gap layouts; `DatasetForImputation` then transposes every sample to `[n_curves, 256]` and yields the index, the corrupted input, the clean reference and both masks.

**5. Output contract.** Whatever the model predicts is only trusted where data is missing. The forward pass ends with `mask * input + (1 - mask) * prediction`, so measured samples pass through untouched and the imputation is confined to the gaps — which is also why the reported metrics measure recovery of the removed values rather than the model's ability to reproduce the input.

## Training

```bash
python main.py --model wavt --dataset_name geolink \
               --dataset_dir pgeoprj/godeep/dados/l2_datasets/imputation-processed-datasets \
               --n_folds 5 --logs GR DTC RHOB NPHI --epochs 1000 --batch_size 32 --lr 1e-3
```

The script loops over the five folds, fits a fresh WavT per fold on the corrupted training partition, keeps the checkpoint with the lowest validation error on the randomly-masked validation partition, and then scores that checkpoint on the (held-out) validation partition under every requested missing pattern. Training is followed immediately by this evaluation, so a single command produces both halves. Note that `--dataset_dir` must be given explicitly: its default (`preprocessed_data`) is not shipped with the repository, and the script exits if the path does not exist.

For the Taranaki subset pass exactly three curve names, in the order they were stored:

```bash
python main.py --model wavt --dataset_name taranaki \
               --dataset_dir pgeoprj/godeep/dados/l2_datasets/imputation-processed-datasets \
               --n_folds 5 --logs GR DTC RHOB
```

Useful training flags: `--seed` fixes every random generator (default `17076`), `--epochs` / `--patience` bound the run, `--optimizer adamw` switches the PyPOTS optimizer, and `--output_dir` (default `trained_models`) is where one log per model and dataset is written, e.g. `trained_models/wavt_geolink.log`.

## Testing

Evaluation is driven by `--missing_pattern`; each value becomes a separate experiment on the held-out partition, and MAE / MSE / RMSE / R² are reported for the masked positions only:

```bash
# only block gaps of 100 samples, and a completely missing GR curve
python main.py --model wavt --dataset_name geolink \
               --dataset_dir pgeoprj/godeep/dados/l2_datasets/imputation-processed-datasets \
               --missing_pattern block profile --blocks_size 100 --profiles GR
```

```bash
# keep the imputations so they can be plotted afterwards
python main.py --model wavt --dataset_name geolink \
               --dataset_dir pgeoprj/godeep/dados/l2_datasets/imputation-processed-datasets \
               --missing_pattern single block --n_points 1 --blocks_size 20 100 \
               --save_imputation --viz_dir viz_results
```

`--save_imputation` dumps, for the last fold only, the clean reference, the corrupted input, the imputation and the mask of each experiment as `.npy` files in `--viz_dir`, which is what the figures of the paper are drawn from. Add `--train_patterns single block block_all profile` if the model should also be trained on gaps that span all curves, otherwise a `block_all` test evaluates a layout the model has never seen.
