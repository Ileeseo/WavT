"""Quick smoke test for the WavT repository.

Runs on CPU with a tiny network and a handful of windows from fold 0 of GeoLink.
`--data-only` checks the data/mask pipeline with NumPy alone (no PyTorch/PyPOTS).

    python examples/quick_test.py --data-only
    python examples/quick_test.py --epochs 1 --n-samples 64
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_mask_X():
    path = ROOT / "data" / "missing.py"
    spec = importlib.util.spec_from_file_location("_wavt_missing", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.mask_X


def make_split(data_dir, n_samples, mask_X, mode):
    data = np.load(data_dir / "geolink_fold_0_well_log_sliced_val.npy")
    data = data[:n_samples]
    x_intact, x, missing_mask, indicating_mask = mask_X(
        data, mode=mode, n_points=1, b_size=[20], rand_pool=["single", "block", "profile"]
    )
    return {
        "X": x.astype(np.float32),
        "X_intact": x_intact.astype(np.float32),
        "indicating_mask": indicating_mask.astype(np.float32),
    }, missing_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "pgeoprj/godeep/dados/l2_datasets/imputation-processed-datasets")
    parser.add_argument("--n-samples", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--data-only", action="store_true",
                        help="check data and masks only; no PyTorch/PyPOTS required")
    args = parser.parse_args()

    np.random.seed(17076)
    mask_X = load_mask_X()
    train_set, train_mask = make_split(args.data_dir, args.n_samples, mask_X, "rand")
    val_set, val_mask = make_split(args.data_dir, args.n_samples, mask_X, "block")

    assert train_set["X"].shape == (args.n_samples, 256, 4)
    assert train_set["indicating_mask"].sum() > 0
    assert val_set["indicating_mask"].sum() > 0
    print(f"data OK: X={train_set['X'].shape}, masked points={int(train_set['indicating_mask'].sum())}")

    if args.data_only:
        print("DATA CHECK PASSED")
        return

    import torch
    from pypots.optim import Adam
    from models.wavt import WavTImputer

    torch.manual_seed(17076)
    model = WavTImputer(
        n_features=4,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        max_len=256,
        dropout=0.0,
        drop_path=0.0,
        batch_size=8,
        epochs=args.epochs,
        patience=2,
        optimizer=Adam(lr=1e-3),
        num_workers=0,
        device="cpu",
        saving_path=None,
        model_saving_strategy=None,
        use_amp=False,
        use_ema=False,
        lr_scheduler=None,
    )
    model.fit(train_set=train_set, val_set=val_set)
    imputation = model.predict(val_set)["imputation"]
    mae = float(np.abs(imputation - val_set["X_intact"])[val_set["indicating_mask"] == 1].mean())
    assert np.isfinite(mae)
    print(f"masked-position MAE after {args.epochs} epoch(s): {mae:.4f}")
    print("QUICK TEST PASSED")


if __name__ == "__main__":
    main()
