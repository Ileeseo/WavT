#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Benchmark per-epoch training time, peak memory and model size for each
imputation network in models.Factory.

Each model is measured via `model.fit(train_set, val_set=None)` with
epochs=1, so the result covers one full pass over the training set
(no validation, no testing). One warmup epoch is run first and excluded
from the reported statistics.

Examples:
    python examples/benchmark_models.py
    python examples/benchmark_models.py --n-train 512 --repeats 1
    python examples/benchmark_models.py --models saits wavt unet --flops --out bench.csv

Note: rf/xgboost/svm train one estimator per feature over
n_sequences * seq_len samples and can be very slow; they must be
requested explicitly. locf/mean require no training and are skipped.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import io
import json
import logging
import os
import pickle
import shutil
import statistics
import sys
import tempfile
import threading
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

logging.basicConfig(format="%(message)s", level=logging.ERROR)
# pypots resets its loggers to INFO during fit, so disable globally.
logging.disable(logging.INFO)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import psutil  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pypots.optim import Adam  # noqa: E402

import models  # noqa: E402
from data import mask_X  # noqa: E402

SKIP_NO_TRAIN = {"locf", "mean"}
SLOW_SHALLOW = {"rf", "xgboost", "svm"}

DEFAULT_MODELS = ["saits", "transformer", "brits", "mrnn", "imputeformer",
                  "unet", "ae", "wetunet", "wavt"]


@dataclass
class BenchResult:
    model: str
    status: str = "ok"  # ok / skipped / failed
    note: str = ""

    params_total: int = 0
    params_trainable: int = 0
    buffers_numel: int = 0
    params_mb: float = 0.0        # fp32 footprint of parameters
    state_dict_mb: float = 0.0    # serialized state_dict size

    epoch_time_mean: float = 0.0
    epoch_time_std: float = 0.0
    epoch_time_min: float = 0.0
    epoch_time_median: float = 0.0
    samples_per_sec: float = 0.0

    peak_mem_mb: float = 0.0      # GPU allocated peak / CPU RSS delta
    peak_reserved_mb: float = 0.0  # GPU only

    flops_gmac: float = float("nan")

    def as_row(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "status": self.status,
            "note": self.note,
            "params_total": self.params_total,
            "params_trainable": self.params_trainable,
            "buffers_numel": self.buffers_numel,
            "params_mb": round(self.params_mb, 3),
            "state_dict_mb": round(self.state_dict_mb, 3),
            "epoch_time_mean_s": round(self.epoch_time_mean, 3),
            "epoch_time_std_s": round(self.epoch_time_std, 3),
            "epoch_time_min_s": round(self.epoch_time_min, 3),
            "epoch_time_median_s": round(self.epoch_time_median, 3),
            "samples_per_sec": round(self.samples_per_sec, 1),
            "peak_mem_mb": round(self.peak_mem_mb, 1),
            "peak_reserved_mb": round(self.peak_reserved_mb, 1),
            "flops_gmac": (
                round(self.flops_gmac, 6)
                if self.flops_gmac == self.flops_gmac
                else ""
            ),
        }


class MemoryTracker:
    """GPU: torch.cuda peak stats; CPU: background RSS sampling."""

    def __init__(self, device: str, sample_interval: float = 0.005):
        self.use_cuda = device.startswith("cuda") and torch.cuda.is_available()
        self.interval = sample_interval
        self.proc = psutil.Process(os.getpid())
        self._baseline = 0
        self._peak_rss = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample_loop(self) -> None:
        while not self._stop.is_set():
            try:
                rss = self.proc.memory_info().rss
                if rss > self._peak_rss:
                    self._peak_rss = rss
            except Exception:
                pass
            time.sleep(self.interval)

    def reset(self) -> None:
        gc.collect()
        if self.use_cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        self._baseline = self.proc.memory_info().rss
        self._peak_rss = self._baseline
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def peak_allocated_mb(self) -> float:
        if self.use_cuda:
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated() / (1024**2)
        return max(0, self._peak_rss - self._baseline) / (1024**2)

    def peak_reserved_mb(self) -> float:
        if self.use_cuda:
            torch.cuda.synchronize()
            return torch.cuda.max_memory_reserved() / (1024**2)
        return 0.0


@contextlib.contextmanager
def suppress_output(enabled: bool = True):
    """Discard stdout/stderr (incl. tqdm bars) while enabled."""
    if not enabled:
        yield
        return
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        yield


def _release(device: str) -> None:
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def count_parameters(module: torch.nn.Module) -> tuple[int, int, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    buffers = sum(b.numel() for b in module.buffers())
    return total, trainable, buffers


def state_dict_size_mb(module: torch.nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    size = len(buf.getvalue()) / (1024**2)
    buf.close()
    return size


def _try_forward(module: torch.nn.Module, X: torch.Tensor, mask: torch.Tensor) -> Any:
    # forward signatures differ across models: pypots models take an input
    # dict, unet/wetunet/wavt take (batch, features, steps), ae takes a
    # flattened (batch, steps * features) tensor.
    inputs = {
        "X": X,
        "missing_mask": mask,
        "X_intact": X.clone(),
        "X_ori": X.clone(),
        "indicating_mask": mask,
    }
    trials = [
        lambda: module(inputs, calc_criterion=False),
        lambda: module(inputs),
        lambda: module({"X": X, "missing_mask": mask}, calc_criterion=False),
        lambda: module(X.transpose(1, 2)),
        lambda: module(X.flatten(1)),
        lambda: module(X, mask),
        lambda: module(X),
    ]
    for trial in trials:
        try:
            return trial()
        except Exception:
            continue
    return None


def estimate_flops(module: torch.nn.Module, seq_len: int, n_features: int,
                   device: str) -> float:
    """Single forward pass in GMACs; returns nan on failure."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception:
        return float("nan")

    try:
        X = torch.rand(1, seq_len, n_features, device=device)
        mask = torch.ones(1, seq_len, n_features, device=device)
        was_training = module.training
        module.eval()
        counter = FlopCounterMode(display=False)
        with torch.no_grad(), counter:
            _try_forward(module, X, mask)
        module.train(was_training)
        total = counter.get_total_flops()
        # RNN kernels (BRITS/MRNN) are opaque to the counter -> report "-" instead of 0
        return total / 2 / 1e9 if total > 0 else float("nan")
    except Exception:
        return float("nan")
    finally:
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


def loading_data(dataset_name: str, data_dir: str | Path,
                 fold: int) -> tuple[np.ndarray, np.ndarray]:
    """Load train/val slices of one fold (same layout as main.py)."""
    data_dir = Path(data_dir)
    with open(data_dir / f"{dataset_name.lower()}_fold_{fold}_well_log_sliced_train.npy", "rb") as f:
        data_train = np.load(f)
    with open(data_dir / f"{dataset_name.lower()}_fold_{fold}_well_log_sliced_val.npy", "rb") as f:
        data_val = np.load(f)
    return data_train, data_val


def build_dataset(data: np.ndarray, mode: str = "rand", n_points: int = 1,
                  b_size: tuple[int, int] | list[int] = (20, 100),
                  profile: int | None = None, fill: bool = False,
                  rand_pool: list[str] | None = None) -> dict[str, np.ndarray]:
    """Build a pypots-style dataset dict (same as main.get_dataset_dict)."""
    X_intact, X, missing_mask, indicating_mask = mask_X(
        data, mode=mode, n_points=n_points, b_size=b_size, feat=profile,
        rand_pool=rand_pool
    )
    if fill:
        X = X.copy()
        X[missing_mask == 0] = np.nan
    return {
        "X": X,
        "X_intact": X_intact,
        "X_ori": X_intact,
        "indicating_mask": indicating_mask,
    }


def benchmark_one(name: str, train_set: dict[str, np.ndarray], *,
                  seq_len: int, n_features: int, batch_size: int,
                  device: str, repeats: int, warmup: int,
                  do_flops: bool, quiet: bool) -> BenchResult:
    res = BenchResult(model=name)

    if name in SKIP_NO_TRAIN:
        res.status = "skipped"
        res.note = "no training required"
        return res

    tmpdir = tempfile.mkdtemp(prefix=f"bench_{name}_")
    try:
        model = models.Factory(
            model=name,
            seq_len=seq_len,
            n_features=n_features,
            batch_size=batch_size,
            epochs=1,
            patience=1,
            optimizer=Adam(lr=1e-3),
            device=device,
            output_dir=tmpdir,
        ).instantiate()

        # disable checkpoint writing so disk IO does not pollute timing
        for attr in ("model_saving_strategy", "saving_strategy"):
            if hasattr(model, attr):
                try:
                    setattr(model, attr, None)
                except Exception:
                    pass

        inner = getattr(model, "model", None)

        if isinstance(inner, torch.nn.Module):
            res.params_total, res.params_trainable, res.buffers_numel = count_parameters(inner)
            res.params_mb = res.params_total * 4 / (1024**2)
            res.state_dict_mb = state_dict_size_mb(inner)
            if do_flops:
                res.flops_gmac = estimate_flops(inner, seq_len, n_features, device)
        else:
            # sklearn-style models: use pickled size as the model footprint
            try:
                res.state_dict_mb = len(pickle.dumps(model)) / (1024**2)
            except Exception:
                pass

        tracker = MemoryTracker(device)

        for _ in range(max(0, warmup)):
            with suppress_output(quiet):
                model.fit(train_set=train_set, val_set=None)
            _release(device)

        times: list[float] = []
        mems: list[float] = []
        rsvd: list[float] = []
        for _ in range(max(1, repeats)):
            tracker.reset()
            t0 = time.perf_counter()
            with suppress_output(quiet):
                model.fit(train_set=train_set, val_set=None)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            mems.append(tracker.peak_allocated_mb())
            rsvd.append(tracker.peak_reserved_mb())
            tracker.stop()
            times.append(t1 - t0)
            _release(device)

        res.epoch_time_mean = statistics.fmean(times)
        res.epoch_time_std = statistics.stdev(times) if len(times) > 1 else 0.0
        res.epoch_time_min = min(times)
        res.epoch_time_median = statistics.median(times)
        res.peak_mem_mb = max(mems)
        res.peak_reserved_mb = max(rsvd)
        res.samples_per_sec = len(train_set["X"]) / res.epoch_time_mean

    except Exception as exc:
        res.status = "failed"
        res.note = f"{type(exc).__name__}: {exc}"
        traceback.print_exc(file=sys.stderr)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        _release(device)

    return res


def print_header(args, n_train: int, device: str) -> None:
    print("=" * 100)
    print("Per-epoch training benchmark: time / memory / model size")
    print("=" * 100)
    print(f"  dataset    : {args.dataset_name} (fold {args.fold})")
    print(f"  train set  : {n_train} sequences, length {args.slice_len}, "
          f"{args.n_features} features")
    print(f"  batch size : {args.batch_size}")
    print(f"  protocol   : {args.warmup} warmup epoch(s) + {args.repeats} measured epoch(s)")
    if device.startswith("cuda"):
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  device     : {device} ({torch.cuda.get_device_name(0)}, {total_gb:.1f} GB)")
    else:
        print(f"  device     : {device}")
    print("=" * 100)


def print_table(results: list[BenchResult]) -> None:
    header = (f"{'model':<12} {'status':<7} {'params':>12} {'size':>10} "
              f"{'epoch(s)':>12} {'std':>8} {'min(s)':>9} {'seq/s':>10} "
              f"{'peak_mem(MB)':>13} {'GMACs':>9}")
    print("\n" + header)
    print("-" * len(header))

    for r in results:
        if r.status != "ok":
            print(f"{r.model:<12} {r.status:<7} {'-':>12} {'-':>10} "
                  f"{'-':>12} {'-':>8} {'-':>9} {'-':>10} {'-':>13} {'-':>9}   {r.note}")
            continue

        flops = f"{r.flops_gmac:.3g}" if r.flops_gmac == r.flops_gmac else "-"
        print(f"{r.model:<12} {r.status:<7} {r.params_total:>12,} "
              f"{r.state_dict_mb:>9.2f}M "
              f"{r.epoch_time_mean:>12.3f} {r.epoch_time_std:>8.3f} "
              f"{r.epoch_time_min:>9.3f} {r.samples_per_sec:>10.1f} "
              f"{r.peak_mem_mb:>13.1f} {flops:>9}")

    print("-" * len(header))

    ok = [r for r in results if r.status == "ok"]
    if ok:
        fastest = min(ok, key=lambda r: r.epoch_time_mean)
        lightest = min(ok, key=lambda r: r.peak_mem_mb)
        smallest = min(ok, key=lambda r: r.params_total)
        print(f"\nfastest      : {fastest.model} ({fastest.epoch_time_mean:.3f} s)")
        print(f"lowest memory: {lightest.model} ({lightest.peak_mem_mb:.1f} MB)")
        print(f"smallest     : {smallest.model} ({smallest.params_total:,} params)")


def save_results(results: list[BenchResult], out_csv: Path | None,
                 out_json: Path | None) -> None:
    rows = [r.as_row() for r in results]
    if out_csv:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nsaved CSV  -> {out_csv}")

    if out_json:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)
        print(f"saved JSON -> {out_json}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        "Per-epoch training benchmark (time / memory / model size)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument("--models", type=str.lower, nargs="+", default=DEFAULT_MODELS,
                   choices=["locf", "mean", "rf", "xgboost", "svm",
                            "saits", "transformer", "brits", "mrnn",
                            "unet", "ae", "wetunet", "wavt", "imputeformer"])
    p.add_argument("--dataset_name", "--dataset", dest="dataset_name",
                   type=str.lower, default="geolink",
                   choices=["geolink", "taranaki", "teapot"])
    p.add_argument("--dataset_dir", type=Path,
                   default=ROOT / "preprocessed_data")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--slice_len", "--seq_len", dest="slice_len", type=int, default=256)
    p.add_argument("--n_features", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--train_patterns", type=str.lower, nargs="+",
                   default=["single", "block", "profile"],
                   choices=["single", "block", "block_all", "profile"],
                   help="missing patterns sampled during training")

    p.add_argument("--repeats", type=int, default=3, help="measured epochs per model")
    p.add_argument("--warmup", type=int, default=1, help="warmup epochs (excluded)")
    p.add_argument("--n_train", "--n-train", dest="n_train", type=int, default=0,
                   help="use only the first N sequences, 0 = all")
    p.add_argument("--device", type=str, default="auto",
                   choices=["auto", "cuda", "cpu"])
    p.add_argument("--flops", action="store_true", default=False,
                   help="also report single-forward GMACs")
    p.add_argument("--quiet", action="store_true", default=True,
                   help="suppress training logs and progress bars")
    p.add_argument("--no_quiet", dest="quiet", action="store_false")
    p.add_argument("--seed", type=int, default=17076)
    p.add_argument("--out", type=Path, default=Path("benchmark_results.csv"))
    p.add_argument("--no_save", action="store_true", default=False)
    p.add_argument("--json", dest="out_json", type=Path, default=None)

    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
        if device == "cuda" and not torch.cuda.is_available():
            print("[warn] CUDA requested but unavailable, falling back to CPU")
            device = "cpu"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)

    data_train, _ = loading_data(args.dataset_name, args.dataset_dir, args.fold)
    if args.n_train and args.n_train > 0:
        data_train = data_train[: args.n_train]

    train_set = build_dataset(data_train, mode="rand",
                              rand_pool=list(args.train_patterns))
    n_train = len(train_set["X"])

    print_header(args, n_train, device)

    shallow = [m for m in args.models if m in SLOW_SHALLOW]
    if shallow:
        print(f"[note] {shallow} train one estimator per feature over "
              f"~{n_train * args.slice_len:,} samples and may be very slow")

    results: list[BenchResult] = []
    for i, name in enumerate(args.models, 1):
        print(f"\n[{i}/{len(args.models)}] benchmarking {name} ...", flush=True)
        res = benchmark_one(
            name,
            train_set,
            seq_len=args.slice_len,
            n_features=args.n_features,
            batch_size=args.batch_size,
            device=device,
            repeats=args.repeats,
            warmup=args.warmup,
            do_flops=args.flops,
            quiet=args.quiet,
        )
        results.append(res)

        if res.status == "ok":
            print(f"    epoch {res.epoch_time_mean:.3f} s | peak mem {res.peak_mem_mb:.1f} MB "
                  f"| params {res.params_total:,} ({res.state_dict_mb:.2f} MB)", flush=True)
        else:
            print(f"    {res.status}: {res.note}", flush=True)

    print_table(results)

    out_csv = None if args.no_save else args.out
    if out_csv is not None and str(out_csv).strip() not in ("", ".", "none"):
        save_results(results, out_csv, args.out_json)
    elif args.out_json is not None:
        save_results(results, None, args.out_json)


if __name__ == "__main__":
    main()
