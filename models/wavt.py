import math
import copy
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

from data import DatasetForImputation
from pypots.imputation.base import BaseNNImputer
from pypots.utils.logging import logger
from pypots.optim import Adam, AdamW

try:
    from pypots.nn.functional import calc_mae as cal_mae
except ImportError:
    try:
        from pypots.utils.metrics import calc_mae as cal_mae
    except ImportError:
        from pypots.utils.metrics import cal_mae

try:
    from pypots.nn.modules.loss import MAE, MSE
except ImportError:
    MAE = MSE = None

from .neuralnet import auto_save_model_if_necessary


def _smooth_l1_loss_per_sample(y_pred, y_true, mask, beta=1.5):
    loss_per_element = F.smooth_l1_loss(y_pred, y_true, reduction='none', beta=beta)
    masked_loss = loss_per_element * mask
    num_valid = mask.sum(dim=(1, 2))
    loss_per_sample = masked_loss.sum(dim=(1, 2)) / (num_valid + 1e-8)
    return loss_per_sample


def _mae_loss(y_pred, y_true, mask):
    y_true = y_true[mask == 1.]
    y_pred = y_pred[mask == 1.]
    return F.l1_loss(y_pred, y_true)


class DWT1D(nn.Module):
    def forward(self, x):
        B, C, L = x.shape
        if L % 2 != 0:
            x = F.pad(x, (0, 1), mode='reflect')
            B, C, L = x.shape
        x = x.reshape(B, C, L // 2, 2)
        cA = (x[..., 0] + x[..., 1]) / math.sqrt(2.0)
        cD = (x[..., 0] - x[..., 1]) / math.sqrt(2.0)
        return cA, cD


class IDWT1D(nn.Module):
    def forward(self, cA, cD):
        B, C, L = cA.shape
        x0 = (cA + cD) / math.sqrt(2.0)
        x1 = (cA - cD) / math.sqrt(2.0)
        x = torch.stack([x0, x1], dim=-1)
        return x.reshape(B, C, L * 2)


class GatedConvStem(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        hidden_dim = in_channels * 2

        self.dw_small = nn.Conv1d(hidden_dim, hidden_dim,
                                  kernel_size=3, padding=1, groups=hidden_dim, bias=False)
        self.dw_medium = nn.Conv1d(hidden_dim, hidden_dim,
                                   kernel_size=7, padding=3, groups=hidden_dim, bias=False)
        self.dw_large = nn.Conv1d(hidden_dim, hidden_dim,
                                  kernel_size=15, padding=7, groups=hidden_dim, bias=False)

        self.pw = nn.Conv1d(hidden_dim * 3, out_channels, kernel_size=1, bias=False)
        self.norm_pw = nn.BatchNorm1d(out_channels)

        self.gate = nn.Conv1d(hidden_dim, out_channels,
                              kernel_size=7, padding=3, bias=False)
        self.norm_gate = nn.BatchNorm1d(out_channels)

        self.gamma = nn.Parameter(torch.zeros(out_channels) + 1e-6)

    def forward(self, x, mask):
        inp = torch.cat([x, mask], dim=1)

        f1 = F.gelu(self.dw_small(inp))
        f2 = F.gelu(self.dw_medium(inp))
        f3 = F.gelu(self.dw_large(inp))

        feat = torch.cat([f1, f2, f3], dim=1)
        feat = self.norm_pw(self.pw(feat))

        gate = torch.sigmoid(self.norm_gate(self.gate(inp)))

        return feat * gate * self.gamma.unsqueeze(0).unsqueeze(-1)


class WaveletIDWTPyramid(nn.Module):
    def __init__(self, in_channels: int, d_model: int):
        super().__init__()
        self.dwt = DWT1D()
        self.idwt = IDWT1D()

        self.conv1a = nn.Conv1d(in_channels, d_model // 4,
                                kernel_size=3, padding=1, bias=False)
        self.conv1d = nn.Conv1d(in_channels, d_model // 4,
                                kernel_size=3, padding=1, bias=False)
        self.conv2a = nn.Conv1d(in_channels, d_model // 4,
                                kernel_size=3, padding=1, bias=False)
        self.conv2d = nn.Conv1d(in_channels, d_model // 4,
                                kernel_size=3, padding=1, bias=False)

        self.proj = nn.Conv1d(d_model // 2, d_model // 2, 1)

    def forward(self, x):
        B, C, L = x.shape
        cA1, cD1 = self.dwt(x)
        f1 = self.idwt(self.conv1a(cA1), self.conv1d(cD1))

        cA2, cD2 = self.dwt(cA1)
        f2_upsampled = self.idwt(self.conv2a(cA2), self.conv2d(cD2))
        f2 = F.interpolate(f2_upsampled, size=L, mode='linear', align_corners=False)

        cat = torch.cat([f1, f2], dim=1)
        return self.proj(cat)


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, dim, max_seq_len=256):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        self.max_seq_len = max_seq_len

    def forward(self, x):
        seq_len = x.shape[-2]
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()


def apply_rotary_pos_emb(q, k, cos, sin):
    d = q.shape[-1] // 2
    q1, q2 = q[..., :d], q[..., d:]
    k1, k2 = k[..., :d], k[..., d:]

    cos1, cos2 = cos[..., :d], cos[..., d:]
    sin1, sin2 = sin[..., :d], sin[..., d:]

    q_rot = torch.cat([q1 * cos1 - q2 * sin1, q1 * sin1 + q2 * cos1], dim=-1)
    k_rot = torch.cat([k1 * cos1 - k2 * sin1, k1 * sin1 + k2 * cos1], dim=-1)
    return q_rot, k_rot


class MultiheadAttentionWithRoPE(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.rope = RotaryPositionalEmbedding(self.d_head)

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)

        cos, sin = self.rope(q)
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if attn_mask is not None:
            attn_weights = attn_weights + attn_mask
        if key_padding_mask is not None:
            attn_weights = attn_weights.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), float('-inf'))
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        attn_out = torch.matmul(attn_weights, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, self.d_model)
        return self.out_proj(attn_out), attn_weights


class MixFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None, dropout: float = 0.1):
        super().__init__()
        if d_ff is None:
            d_ff = d_model * 4
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_model, d_ff, bias=False)
        self.dw = nn.Conv1d(d_ff, d_ff, kernel_size=3, padding=1, groups=d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.gamma = nn.Parameter(torch.zeros(d_model) + 1e-6)

    def forward(self, x):
        u = self.w1(x)
        v = self.w2(x)
        v = v.permute(0, 2, 1)
        v = self.dw(v)
        v = v.permute(0, 2, 1)
        out = F.gelu(u) * v
        out = self.dropout(out)
        out = self.w3(out)
        return out * self.gamma.unsqueeze(0).unsqueeze(1)


class StochasticDepth(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1 - self.drop_prob
        mask = torch.empty(x.size(0), 1, 1, device=x.device, dtype=x.dtype).bernoulli_(keep_prob)
        return x * mask / keep_prob


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 8,
                 d_ff: int | None = None, dropout: float = 0.1,
                 drop_path: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiheadAttentionWithRoPE(d_model, n_heads, dropout)
        self.gamma_attn = nn.Parameter(torch.zeros(d_model) + 1e-6)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = MixFFN(d_model, d_ff, dropout)
        self.drop_path = StochasticDepth(drop_path)

    def forward(self, x):
        x = x + self.drop_path(
            self.attn(self.norm1(x))[0] * self.gamma_attn.unsqueeze(0).unsqueeze(1)
        )
        x = x + self.drop_path(self.ffn(self.norm2(x)))
        return x


class OutputRefinement(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3,
                               padding=1, groups=channels, bias=False)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3,
                               padding=1, groups=channels, bias=False)
        self.gate = nn.Conv1d(channels * 2, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(channels) + 1e-6)

    def forward(self, x):
        shortcut = x
        f1 = F.gelu(self.conv1(x))
        f2 = torch.sigmoid(self.conv2(x))
        gated = torch.cat([f1, f2], dim=1)
        out = self.gate(gated) * self.gamma.unsqueeze(0).unsqueeze(-1)
        return x + out


class WavT(nn.Module):
    def __init__(self,
                 in_channels: int = 4,
                 d_model: int = 144,
                 n_layers: int = 4,
                 n_heads: int = 6,
                 d_ff: int | None = None,
                 max_len: int = 256,
                 dropout: float = 0.1,
                 drop_path: float = 0.05):
        super().__init__()
        self.max_len = max_len
        if d_ff is None:
            d_ff = d_model * 3

        self.stem = GatedConvStem(in_channels, d_model // 2)
        self.wavelet = WaveletIDWTPyramid(in_channels, d_model)
        self.embed_proj = nn.Conv1d(d_model, d_model, 1)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout,
                             drop_path=drop_path * (i + 1) / n_layers)
            for i in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        self.output = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, in_channels),
        )
        self.refine = OutputRefinement(in_channels)

        self.skip_proj = nn.Conv1d(d_model // 2, d_model, 1)
        self.skip_gate = nn.Parameter(torch.tensor(0.2))

        self.mask_reg_prob = 0.15

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, missing_mask=None):
        B, C, L = x.shape
        orig_L = L

        if L < self.max_len:
            pad_len = self.max_len - L
            x = F.pad(x, (0, pad_len), mode='constant', value=0)
            if missing_mask is not None:
                missing_mask = F.pad(missing_mask, (0, pad_len), mode='constant', value=0)
        elif L > self.max_len:
            x = x[:, :, :self.max_len]
            if missing_mask is not None:
                missing_mask = missing_mask[:, :, :self.max_len]
            orig_L = self.max_len

        if missing_mask is None:
            missing_mask = (x != 0).float()

        x_input = x

        if self.training and self.mask_reg_prob > 0:
            reg_mask = torch.bernoulli(
                missing_mask * (1 - self.mask_reg_prob)
                + (1 - missing_mask) * 0.0
            )
            x = x * reg_mask
            missing_mask = reg_mask

        feat_time = self.stem(x, missing_mask)
        feat_wave = self.wavelet(x)
        skip = self.skip_proj(feat_wave)

        feat = torch.cat([feat_time, feat_wave], dim=1)
        feat = self.embed_proj(feat)
        x = feat.permute(0, 2, 1)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        x = x + self.skip_gate * skip.permute(0, 2, 1)

        out = self.output(x)
        out = out.permute(0, 2, 1)
        out = self.refine(out)

        out = missing_mask * x_input + (1 - missing_mask) * out
        out = out[:, :, :orig_L]
        return out


class EMA:
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.register()

    def register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.shadow[name].clone()


class WavTImputer(BaseNNImputer):
    def __init__(self,
                 n_features: int = 4,
                 d_model: int = 144,
                 n_layers: int = 4,
                 n_heads: int = 6,
                 d_ff: int | None = None,
                 max_len: int = 256,
                 dropout: float = 0.1,
                 drop_path: float = 0.05,
                 batch_size: int = 32,
                 epochs: int = 100,
                 patience: Optional[int] = None,
                 optimizer: Adam | AdamW = AdamW(lr=0.001),
                 num_workers: int = 0,
                 device: Optional[Union[str, torch.device, list]] = None,
                 saving_path: Optional[str] = None,
                 model_saving_strategy: str = "best",
                 use_amp: bool = True,
                 loss_beta: float = 1.0,
                 grad_clip_norm: float = 1.0,
                 ema_decay: float = 0.999,
                 use_ema: bool = True,
                 lr_scheduler: str = 'cosine_restart',
                 ):
        if MAE is not None:
            super().__init__(
                training_loss=MAE,
                validation_metric=MSE,
                batch_size=batch_size,
                epochs=epochs,
                patience=patience,
                num_workers=num_workers,
                device=device,
                enable_amp=use_amp,
                saving_path=saving_path,
                model_saving_strategy=model_saving_strategy,
            )
        else:
            super().__init__(
                batch_size, epochs, patience,
                num_workers, device, saving_path, model_saving_strategy,
            )
        self.n_features = n_features
        self.model = WavT(
            in_channels=n_features,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            max_len=max_len,
            dropout=dropout,
            drop_path=drop_path,
        )
        self._print_model_size()
        self._send_model_to_given_device()

        self.optimizer_wrapper = optimizer
        self.optimizer_wrapper.init_optimizer(self.model.parameters())

        real_opt = None
        for attr in ['optimizer', '_optimizer', '_optim']:
            if hasattr(self.optimizer_wrapper, attr):
                candidate = getattr(self.optimizer_wrapper, attr)
                if isinstance(candidate, torch.optim.Optimizer):
                    real_opt = candidate
                    break
        if real_opt is None:
            lr = getattr(self.optimizer_wrapper, 'lr', 0.001)
            weight_decay = getattr(self.optimizer_wrapper, 'weight_decay', 0.0)
            real_opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
            logger.warning(f"无法提取真实优化器，已新建 AdamW lr={lr}。")
        self.optimizer = real_opt

        if lr_scheduler == 'cosine_restart':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer, T_0=20, T_mult=2, eta_min=1e-6
            )
        else:
            self.scheduler = None
        self.lr_scheduler_type = lr_scheduler

        self.ema = EMA(self.model, decay=ema_decay) if use_ema else None
        self.use_ema = use_ema

        self.use_amp = use_amp and torch.cuda.is_available()
        self.scaler = GradScaler(enabled=self.use_amp)
        self.loss_beta = loss_beta
        self.grad_clip_norm = grad_clip_norm
        self.base_lr = self.optimizer.defaults['lr']

    def _assemble_input_for_training(self, data):
        _, X, X_intact, missing_mask, indicating_mask = \
            self._send_data_to_given_device(data)
        return {"X": X, "X_intact": X_intact,
                "missing_mask": missing_mask,
                "indicating_mask": indicating_mask}

    def _assemble_input_for_validating(self, data):
        return self._assemble_input_for_training(data)

    def _assemble_input_for_testing(self, data):
        return self._assemble_input_for_validating(data)

    def _train_model(self, training_loader, val_loader):
        self.best_loss = float("inf")
        self.best_model_dict = None

        try:
            training_step = 0
            for epoch in range(self.epochs):
                if self.lr_scheduler_type == 'cosine_restart':
                    self.scheduler.step()
                    current_lr = self.optimizer.param_groups[0]['lr']
                else:
                    current_lr = self.base_lr * (1 - (epoch / self.epochs) * 0.5)
                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] = current_lr

                self.model.train()
                epoch_loss = []
                for idx, data in enumerate(training_loader):
                    training_step += 1
                    self.optimizer.zero_grad()
                    inp = self._assemble_input_for_training(data)

                    with autocast(enabled=self.use_amp):
                        imputed = self.model.forward(inp["X"], inp["missing_mask"])

                        l_rec_vec = _smooth_l1_loss_per_sample(imputed, inp["X"], inp["missing_mask"], beta=self.loss_beta)
                        l_imp_vec = _smooth_l1_loss_per_sample(imputed, inp["X_intact"], inp["indicating_mask"], beta=self.loss_beta)

                        miss_ratio = 1 - inp["indicating_mask"].mean(dim=(1, 2))
                        alpha = 0.5 + 0.5 * miss_ratio
                        loss = ((1 - alpha) * l_rec_vec + alpha * l_imp_vec).mean()

                    self.scaler.scale(loss).backward()
                    if self.grad_clip_norm > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                    if self.ema is not None:
                        self.ema.update()

                    epoch_loss.append(loss.item())
                    if self.summary_writer is not None:
                        self._save_log_into_tb_file(training_step, "training", {"loss": loss})

                mean_train = float(np.mean(epoch_loss))

                if val_loader is not None:
                    self.model.eval()

                    if self.ema is not None:
                        current_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                        self.ema.apply_shadow()

                    coll = []
                    with torch.no_grad():
                        for data in val_loader:
                            inp_ = self._assemble_input_for_validating(data)
                            coll.append(self.model.forward(inp_["X"], inp_["missing_mask"]))

                    if self.ema is not None:
                        self.model.load_state_dict(current_state)

                    coll = torch.cat(coll).moveaxis(1, -1).cpu().detach().numpy()
                    mean_val = cal_mae(
                        coll, val_loader.dataset.X_intact.numpy(),
                        val_loader.dataset.indicating_mask.numpy())

                    if self.summary_writer is not None:
                        self._save_log_into_tb_file(epoch, "validating", {"imputation_loss": torch.tensor(mean_val)})

                    logger.info(f"epoch {epoch}: lr={current_lr:.6f}, training loss {mean_train:.4f}, validating loss {mean_val:.4f}")
                    mean_loss = mean_val
                else:
                    logger.info(f"epoch {epoch}: lr={current_lr:.6f}, train {mean_train:.4f}")
                    mean_loss = mean_train

                if mean_loss < self.best_loss:
                    self.best_loss = mean_loss
                    self.best_model_dict = self.model.state_dict()
                    self.patience = self.original_patience
                    auto_save_model_if_necessary(
                        self,
                        saving_name=f"{self.__class__.__name__}_epoch{epoch}_loss{mean_loss:.4f}",
                        confirm_saving=(self.model_saving_strategy == "better"),
                    )
                else:
                    self.patience -= 1

                if self.patience <= 0:
                    logger.info("Patience expired. Stopping training.")
                    break

        except Exception as e:
            logger.error(f"Exception: {e}")
            import traceback
            traceback.print_exc()
            if self.best_model_dict is None:
                raise RuntimeError("Training interrupted before any checkpoint. See error above.")
            else:
                logger.warning("Training interrupted. Using best checkpoint so far.")

        if self.best_loss == float("inf"):
            raise ValueError("best_loss is NaN after training.")
        logger.info("Training finished.")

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
        auto_save_model_if_necessary(self, training_finished=True, confirm_saving=True)

    def predict(self, test_set, file_type="h5py"):
        self.model.eval()
        if self.ema is not None:
            current_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            self.ema.apply_shadow()

        test_set = DatasetForImputation(test_set)
        test_loader = DataLoader(
            test_set, batch_size=self.batch_size,
            shuffle=False, num_workers=self.num_workers)
        coll = []
        with torch.no_grad():
            for data in test_loader:
                inp = self._assemble_input_for_testing(data)
                coll.append(self.model.forward(inp["X"], inp["missing_mask"]))

        if self.ema is not None:
            self.model.load_state_dict(current_state)

        imputation = torch.cat(coll).moveaxis(1, -1).cpu().detach().numpy()
        return {"imputation": imputation}

    def impute(self, X, file_type="h5py"):
        logger.warning("DeprecationWarning: use .predict() instead.")
        return self.predict(X, file_type=file_type)["imputation"]
