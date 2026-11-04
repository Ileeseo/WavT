'''
WETU-Net v2: Wavelet-Enhanced Transformer U-Net
  — Multi-Scale Gated Large Kernel Attention + Positional Encoding

A hybrid architecture for well-log imputation that combines:
  1. UNet encoder-decoder —— multi-scale hierarchical feature extraction
  2. Transformer —— long-range dependency modeling via self-attention
  3. Wavelet transform (DWT/IDWT) —— multi-resolution analysis & lossless down/up sampling
  4. Multi-Scale Large Kernel Attention (MS-LKA) with Gating —— parallel
     depthwise convs at scales 7, 13, 21 + feature x gate gating
  5. Learnable Positional Encoding for Transformer bottleneck

Architecture overview:
  Input → Stem Conv
    ├── Encoder × 4: WaveletGatedAttnBlock → DWT (detail saved as skip)
    ├── Bottleneck: Conv → WaveletGatedAttnBlock → +PE → Transformer × N
    └── Decoder × 4: IDWT (+detail) → AttentionFusion → WaveletGatedAttnBlock
  → Final Conv → Output

Reference papers:
  - WaveCNet / Multi-level Wavelet CNN (Li et al., 2020)
  - VAN: Visual Attention Network (Guo et al., 2022) — LKA inspiration
  - ConvNeXt v2 / Gated Linear Units — feature x gate design
  - U-Net (Ronneberger et al., 2015)
  - Attention Is All You Need (Vaswani et al., 2017)

This implementation follows the PyPOTS BaseNNImputer design pattern
so it integrates seamlessly into the existing benchmark pipeline.
'''

import math
import os
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import DatasetForImputation
# ── BaseNNImputer 兼容导入 (新旧 pypots) ──
try:
    from pypots.imputation.base import BaseNNImputer
except ImportError:
    from pypots.imputation import BaseNNImputer
from pypots.utils.logging import logger
from pypots.optim import Adam, AdamW

# ── 指标函数兼容导入 (新旧 pypots) ──
try:
    from pypots.utils.metrics import calc_mae
    cal_mae = calc_mae
except ImportError:
    try:
        from pypots.nn.functional import calc_mae
        cal_mae = calc_mae
    except ImportError:
        from pypots.utils.metrics import cal_mae


def _mae_loss(y_pred: torch.Tensor, y_true: torch.Tensor,
              mask: torch.Tensor) -> torch.Tensor:
    """Masked MAE loss (same interface as _reconstruction_loss but L1)."""
    y_true = y_true[mask == 1.]
    y_pred = y_pred[mask == 1.]
    return torch.nn.functional.l1_loss(y_pred, y_true)


# ═══════════════════════════════════════════════════════════════════════
#  1.  Haar Wavelet Transform  (1D)
# ═══════════════════════════════════════════════════════════════════════

class DWT1D(nn.Module):
    """1D Discrete Wavelet Transform using Haar wavelet (downsampling by 2).

    Decomposes a signal into:
      - cA (approximation / low-frequency):  (x[2n] + x[2n+1]) / √2
      - cD (detail / high-frequency):        (x[2n] - x[2n+1]) / √2

    Fully differentiable — gradients flow through both paths.
    """

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, L = x.shape
        if L % 2 != 0:
            x = F.pad(x, (0, 1), mode='reflect')
            B, C, L = x.shape
        x_r = x.reshape(B, C, L // 2, 2)
        cA = (x_r[..., 0] + x_r[..., 1]) / math.sqrt(2.0)
        cD = (x_r[..., 0] - x_r[..., 1]) / math.sqrt(2.0)
        return cA, cD  # both [B, C, L//2]


class IDWT1D(nn.Module):
    """1D Inverse Discrete Wavelet Transform using Haar wavelet (upsampling by 2).

    Reconstructs from:
      x[2n]   = (cA[n] + cD[n]) / √2
      x[2n+1] = (cA[n] - cD[n]) / √2
    """

    def forward(self, cA: torch.Tensor, cD: torch.Tensor) -> torch.Tensor:
        B, C, L_half = cA.shape
        x0 = (cA + cD) / math.sqrt(2.0)
        x1 = (cA - cD) / math.sqrt(2.0)
        x = torch.stack([x0, x1], dim=-1)          # [B, C, L_half, 2]
        return x.reshape(B, C, L_half * 2)         # [B, C, L]


# ═══════════════════════════════════════════════════════════════════════
#  2.  Attention Modules
# ═══════════════════════════════════════════════════════════════════════

class MultiScaleLargeKernelAttn(nn.Module):
    """Multi-Scale Large Kernel Attention with Gating + LayerScale.

    Parallel depthwise convolutions at multiple scales → concat → GLU split
    (feature & gate) → GELU × Sigmoid → 1×1 proj → LayerScale.

    Design:
      x → [DWConv_k7, DWConv_k13, DWConv_k21] (parallel, groups=channels)
        → concat → Conv1x1 → split: feature→GELU, gate→Sigmoid
        → feature × gate → Conv1x1 proj → LayerScale

    LayerScale (per-channel gamma, initialized 1e-6) ensures the block starts
    as near-identity, so gradients flow freely through the residual at early
    training steps.  Gamma is learned and grows only when useful.
    """

    def __init__(self, channels: int,
                 kernel_sizes: list[int] | None = None):
        super().__init__()
        if kernel_sizes is None:
            kernel_sizes = [7, 13, 21]
        self.num_scales = len(kernel_sizes)

        # Multi-scale depthwise convs (group-wise, no channel mixing)
        self.dw_convs = nn.ModuleList([
            nn.Conv1d(channels, channels, k, padding=k // 2,
                      groups=channels, bias=False)
            for k in kernel_sizes
        ])

        # GLU: fuse → split into feature & gate halves
        self.fc = nn.Conv1d(channels * self.num_scales, channels * 2, 1,
                            bias=False)

        # Final projection
        self.proj = nn.Conv1d(channels, channels, 1, bias=False)

        # LayerScale: per-channel learnable scale (near-identity init)
        self.gamma = nn.Parameter(torch.zeros(channels) + 1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L]
        branches = [dw(x) for dw in self.dw_convs]        # [B, C, L] × N
        cat = torch.cat(branches, dim=1)                   # [B, N*C, L]

        a, b = self.fc(cat).chunk(2, dim=1)               # each [B, C, L]
        out = F.gelu(a) * torch.sigmoid(b)                 # [B, C, L]
        out = self.proj(out)                               # [B, C, L]

        # LayerScale: at init gamma≈0 → output≈0 → block behaves as identity
        return out * self.gamma.unsqueeze(0).unsqueeze(-1)


class AttentionFusion(nn.Module):
    """Fuses two feature maps via learned channel-gated blending.

    Used in skip connections: combines encoder feature with decoder feature
    with a learnable ratio per channel.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels * 2, channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, dec_f: torch.Tensor,
                enc_f: torch.Tensor) -> torch.Tensor:
        # dec_f, enc_f: [B, C, L]
        fused = torch.cat([dec_f, enc_f], dim=1)
        g = self.gate(fused)                          # blending weights
        return dec_f * g + enc_f * (1 - g)


# ═══════════════════════════════════════════════════════════════════════
#  3.  Building Blocks
# ═══════════════════════════════════════════════════════════════════════

class ConvBlock(nn.Module):
    """Conv1d → BatchNorm → ReLU (optional residual)."""

    def __init__(self, in_ch: int, out_ch: int,
                 kernel_size: int = 3, stride: int = 1,
                 padding: int | None = None, residual: bool = False):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size,
                              stride, padding, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.residual = residual and (in_ch == out_ch) and (stride == 1)
        if in_ch != out_ch and residual:
            self.skip = nn.Conv1d(in_ch, out_ch, 1, bias=False)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn(self.conv(x)))
        if self.residual:
            out = out + self.skip(x)
        return out


class WaveletGatedAttnBlock(nn.Module):
    """Core building block of WETU-Net v2.

    Order: LayerNorm → Multi-Scale Gated LKA → Residual (pre-norm).
    """

    def __init__(self, channels: int,
                 kernel_sizes: list[int] | None = None):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.ms_attn = MultiScaleLargeKernelAttn(channels, kernel_sizes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        # LayerNorm on [B, L, C] — permute, norm, permute back
        x = x.permute(0, 2, 1)          # [B, L, C]
        x = self.norm(x)
        x = x.permute(0, 2, 1)          # [B, C, L]
        x = self.ms_attn(x)
        return x + shortcut


class PositionalEncoding(nn.Module):
    """Learnable Positional Encoding for 1D sequences.

    Adds a learnable position embedding to the input before feeding into
    the Transformer — allows the model to use sequence order information.
    """

    def __init__(self, d_model: int, max_len: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerBlock(nn.Module):
    """Post-norm Transformer Encoder layer.

    Multi-head Self-Attention → residual → FFN (GELU) → residual.
    Positional encoding is applied *once* before the first block,
    not inside each block.
    """

    def __init__(self, d_model: int, n_heads: int = 8,
                 d_ff: int | None = None, dropout: float = 0.1):
        super().__init__()
        if d_ff is None:
            d_ff = d_model * 4
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads,
                                          dropout=dropout,
                                          batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d_model]  (already with positional encoding)
        x = x + self.dropout(
            self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0])
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


# ═══════════════════════════════════════════════════════════════════════
#  4.  WETU-Net Architecture
# ═══════════════════════════════════════════════════════════════════════

class WETUNet(nn.Module):
    """Wavelet-Enhanced Transformer U-Net with Multi-Scale Gated Attention.

    Parameters
    ----------
    in_channels : int
        Number of input channels (features). Default 4 (GR, DTC, RHOB, NPHI).
    base_channels : int
        Channel count after stem conv; doubles each encoder stage. Default 16.
    depth : int
        Number of encoder / decoder stages. Default 4.
    transformer_layers : int
        Number of Transformer blocks in the bottleneck. Default 2.
    transformer_heads : int
        Number of attention heads in each Transformer block. Default 4.
    max_seq_len : int
        Maximum sequence length (for positional encoding). Default 256.
    use_attention_fusion : bool
        Whether to use learned gated fusion in skip connections
        (in addition to the IDWT skip). Default True.
    kernel_sizes : list[int] | None
        Kernel sizes for multi-scale depthwise convs. Default [7, 13, 21].
    """

    def __init__(self,
                 in_channels: int = 4,
                 base_channels: int = 32,
                 depth: int = 3,
                 transformer_layers: int = 2,
                 transformer_heads: int = 4,
                 max_seq_len: int = 256,
                 use_attention_fusion: bool = True,
                 kernel_sizes: list[int] | None = None):
        super().__init__()
        self.depth = depth

        # ---- Stem ----
        self.stem = ConvBlock(in_channels, base_channels,
                              kernel_size=7, residual=False)

        # ---- Encoder ----
        self.enc_attn = nn.ModuleList()   # gated attention blocks
        self.enc_conv = nn.ModuleList()   # channel adjustment between stages
        self.dwt = DWT1D()

        in_ch = base_channels
        for i in range(depth):
            self.enc_attn.append(WaveletGatedAttnBlock(in_ch, kernel_sizes))
            next_ch = base_channels * (2 ** (i + 1))
            self.enc_conv.append(
                ConvBlock(in_ch, next_ch, kernel_size=3, residual=False))
            in_ch = next_ch

        # ---- Bottleneck ----
        bottle_ch = in_ch   # = base_channels * 2^{depth}
        self.bottleneck_conv = ConvBlock(bottle_ch, bottle_ch,
                                         kernel_size=3, residual=True)
        self.bottleneck_attn = WaveletGatedAttnBlock(bottle_ch, kernel_sizes)

        # Positional encoding applied once before the Transformer stack
        self.pos_encoding = PositionalEncoding(bottle_ch, max_len=max_seq_len)

        # Transformer stack
        self.transformer = nn.Sequential(*[
            TransformerBlock(bottle_ch,
                             n_heads=transformer_heads,
                             d_ff=bottle_ch * 2)
            for _ in range(transformer_layers)
        ])
        self.transformer_norm = nn.LayerNorm(bottle_ch)

        # ---- Decoder ----
        self.dec_conv = nn.ModuleList()   # channel reduction
        self.dec_attn = nn.ModuleList()   # gated attention blocks
        self.dec_fusion = nn.ModuleList() if use_attention_fusion else None
        self.idwt = IDWT1D()

        for i in range(depth - 1, -1, -1):
            stage_ch = base_channels * (2 ** i)
            self.dec_conv.append(
                ConvBlock(in_ch, stage_ch, kernel_size=3, residual=False))
            self.dec_attn.append(WaveletGatedAttnBlock(stage_ch, kernel_sizes))
            if use_attention_fusion:
                self.dec_fusion.append(AttentionFusion(stage_ch))
            in_ch = stage_ch

        # ---- Final projection ----
        self.final_conv = nn.Sequential(
            ConvBlock(base_channels, base_channels, kernel_size=3, residual=True),
            nn.Conv1d(base_channels, in_channels, kernel_size=1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor  [B, C_in, L]

        Returns
        -------
        out : torch.Tensor  [B, C_in, L]
        """
        # ---- Stem ----
        x = self.stem(x)                     # [B, base_ch, L]

        # ---- Encoder ----
        skip_cd = []                         # DWT detail coefficients
        enc_feats = []                       # raw encoder features for fusion

        for i in range(self.depth):
            x = self.enc_attn[i](x)          # attention block
            enc_feats.append(x)
            cA, cD = self.dwt(x)             # DWT: downsample
            skip_cd.append(cD)               # store detail as skip
            x = self.enc_conv[i](cA)         # channel projection

        # ---- Bottleneck ----
        x = self.bottleneck_conv(x)          # [B, bottle_ch, L_bot]
        x = self.bottleneck_attn(x)
        B, C, L = x.shape
        x = x.permute(0, 2, 1)               # [B, L, C]  for Transformer
        x = self.pos_encoding(x)             # + learnable position encoding
        x = self.transformer(x)
        x = self.transformer_norm(x)
        x = x.permute(0, 2, 1)               # [B, C, L]

        # ---- Decoder ----
        for i in range(self.depth):
            x = self.dec_conv[i](x)          # channel reduction
            cD = skip_cd[self.depth - 1 - i] # encoder detail skip
            enc_f = enc_feats[self.depth - 1 - i]
            x = self.idwt(x, cD)             # IDWT upsample using detail
            # optional learned fusion
            if self.dec_fusion is not None:
                x = self.dec_fusion[i](x, enc_f)
            x = self.dec_attn[i](x)          # attention block

        # ---- Final projection ----
        return self.final_conv(x)            # [B, C_in, L]


# ═══════════════════════════════════════════════════════════════════════
#  5.  PyPOTS-compatible Wrapper
# ═══════════════════════════════════════════════════════════════════════

class WETUNetImputer(BaseNNImputer):
    """Imputation model based on WETU-Net v2.

    Follows the BaseNNImputer interface (PyPOTS) so it can be used
    directly in the existing benchmark pipeline.

    Training objective:
      loss = MAE(observed) + MAE(imputed)     … same as SAITS
    """

    def __init__(self,
                 n_features: int = 4,
                 base_channels: int = 32,
                 depth: int = 3,
                 transformer_layers: int = 2,
                 transformer_heads: int = 4,
                 max_seq_len: int = 256,
                 use_attention_fusion: bool = True,
                 kernel_sizes: list[int] | None = None,
                 batch_size: int = 32,
                 epochs: int = 100,
                 patience: Optional[int] = None,
                 optimizer: Adam | AdamW = AdamW(lr=0.001),
                 num_workers: int = 0,
                 device: Optional[Union[str, torch.device, list]] = None,
                 saving_path: Optional[str] = None,
                 model_saving_strategy: str = "best"):
        super().__init__(
            batch_size, epochs, patience,
            num_workers, device, saving_path, model_saving_strategy,
        )

        self.n_features = n_features

        # Build the core architecture
        self.model = WETUNet(
            in_channels=n_features,
            base_channels=base_channels,
            depth=depth,
            transformer_layers=transformer_layers,
            transformer_heads=transformer_heads,
            max_seq_len=max_seq_len,
            use_attention_fusion=use_attention_fusion,
            kernel_sizes=kernel_sizes,
        )

        self._print_model_size()
        self._send_model_to_given_device()

        self.optimizer = optimizer
        self.optimizer.init_optimizer(self.model.parameters())

    # ── data assembly ────────────────────────────────────────────

    def _assemble_input_for_training(self, data):
        _, X, X_intact, missing_mask, indicating_mask = \
            self._send_data_to_given_device(data)
        return {
            "X": X,
            "X_intact": X_intact,
            "missing_mask": missing_mask,         # 0 where nan, 1 otherwise
            "indicating_mask": indicating_mask,   # 1 where artificially masked
        }

    def _assemble_input_for_validating(self, data):
        return self._assemble_input_for_training(data)

    def _assemble_input_for_testing(self, data):
        return self._assemble_input_for_validating(data)

    # ── training ─────────────────────────────────────────────────

    def _train_model(self, training_loader, val_loader):
        self.best_loss = float("inf")
        self.best_model_dict = None

        try:
            training_step = 0
            for epoch in range(self.epochs):
                self.model.train()
                epoch_loss = []

                for idx, data in enumerate(training_loader):
                    training_step += 1
                    self.optimizer.zero_grad()

                    inp = self._assemble_input_for_training(data)
                    results = {}

                    results["imputed_data"] = self.model.forward(inp["X"])

                    # MAE loss — same as SAITS, comparable across models
                    l_rec = _mae_loss(
                        results["imputed_data"], inp["X"], inp["missing_mask"])
                    l_imp = _mae_loss(
                        results["imputed_data"], inp["X_intact"],
                        inp["indicating_mask"])
                    results["loss"] = l_rec + l_imp

                    results["loss"].backward()
                    self.optimizer.step()
                    epoch_loss.append(results["loss"].item())

                    if self.summary_writer is not None:
                        self._save_log_into_tb_file(
                            training_step, "training", results)

                mean_train = float(np.mean(epoch_loss))

                # ── validation ──
                if val_loader is not None:
                    self.model.eval()
                    imputation_collector = []
                    with torch.no_grad():
                        for data in val_loader:
                            inp_ = self._assemble_input_for_validating(data)
                            pred_ = self.model.forward(inp_["X"])
                            imputation_collector.append(pred_)

                    imputation_collector = torch.cat(imputation_collector)
                    imputation_collector = imputation_collector.moveaxis(1, -1).cpu().detach().numpy()

                    mean_val_loss = cal_mae(
                        imputation_collector,
                        val_loader.dataset.X_intact.numpy(),
                        val_loader.dataset.indicating_mask.numpy(),
                    )

                    if self.summary_writer is not None:
                        self._save_log_into_tb_file(
                            epoch, "validating", {"imputation_loss": mean_val_loss})

                    logger.info(
                        f"epoch {epoch}: "
                        f"training loss {mean_train:.4f}, "
                        f"validating loss {mean_val_loss:.4f}")
                    mean_loss = mean_val_loss
                else:
                    logger.info(f"epoch {epoch}: train {mean_train:.4f}")
                    mean_loss = mean_train

                # ── checkpointing ──
                if mean_loss < self.best_loss:
                    self.best_loss = mean_loss
                    self.best_model_dict = self.model.state_dict()
                    self.patience = self.original_patience
                    self._auto_save_model_if_necessary(
                        training_finished=False,
                        saving_name=(
                            f"{self.__class__.__name__}"
                            f"_epoch{epoch}_loss{mean_loss:.4f}"),
                    )
                else:
                    self.patience -= 1

                if self.patience <= 0:
                    logger.info("Patience expired. Stopping training.")
                    break

        except Exception as e:
            logger.error(f"Exception: {e}")
            if self.best_model_dict is None:
                raise RuntimeError(
                    "Training was interrupted before any checkpoint. "
                    "See error above.")
            else:
                logger.warning(
                    "Training interrupted. Using best checkpoint so far.")

        if self.best_loss == float("inf"):
            raise ValueError("best_loss is NaN after training.")
        logger.info("Training finished.")

    # ── public API ───────────────────────────────────────────────

    def fit(self, train_set, val_set=None):
        training_set = DatasetForImputation(train_set)
        training_loader = DataLoader(
            training_set, batch_size=self.batch_size,
            shuffle=True, num_workers=self.num_workers)

        val_loader = None
        if val_set is not None:
            val_set = DatasetForImputation(val_set)
            val_loader = DataLoader(
                val_set, batch_size=self.batch_size,
                shuffle=False, num_workers=self.num_workers)

        self._train_model(training_loader, val_loader)
        self.model.load_state_dict(self.best_model_dict)
        self.model.eval()
        self._auto_save_model_if_necessary(training_finished=True)

    def predict(self, test_set, file_type="h5py"):
        self.model.eval()
        test_set = DatasetForImputation(test_set)
        test_loader = DataLoader(
            test_set, batch_size=self.batch_size,
            shuffle=False, num_workers=self.num_workers)

        coll = []
        with torch.no_grad():
            for data in test_loader:
                inp = self._assemble_input_for_testing(data)
                pred = self.model.forward(inp["X"])
                coll.append(pred)

        imputation = torch.cat(coll).moveaxis(1, -1).cpu().detach().numpy()
        return {"imputation": imputation}

    def impute(self, X, file_type="h5py"):
        logger.warning("DeprecationWarning: use .predict() instead.")
        return self.predict(X, file_type=file_type)["imputation"]
