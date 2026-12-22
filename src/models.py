import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    """Reversible Instance Normalization for non-stationary glucose time series."""
    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps

    def normalize(self, x):
        mean = x.mean(dim=1, keepdim=True)
        std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
        return (x - mean) / std, mean, std


class DeepPatchTST(nn.Module):
    """Multi-Quantile Patch Time-Series Transformer (~2.5M params)."""
    def __init__(self, seq_len=48, horizon=12, n_quantiles=3, patch_len=6, stride=3, d_model=192, nhead=6, num_layers=4):
        super().__init__()
        self.revin = RevIN()
        self.patch_len = patch_len
        self.stride = stride
        self.horizon = horizon
        self.n_quantiles = n_quantiles
        self.num_patches = (seq_len - patch_len) // stride + 1

        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=0.15, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(self.num_patches * d_model),
            nn.Linear(self.num_patches * d_model, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, horizon * n_quantiles),
        )

    def forward(self, x):
        x_norm, mean, std = self.revin.normalize(x)
        patches = x_norm.squeeze(-1).unfold(1, self.patch_len, self.stride)
        h = self.patch_proj(patches) + self.pos_embed
        h = self.encoder(h).reshape(x.size(0), -1)
        out = self.head(h).view(x.size(0), self.horizon, self.n_quantiles)
        return out * std + mean


class DeepBiGRUAttn(nn.Module):
    """3-Layer Bidirectional GRU + Multi-Head Temporal Self-Attention (~2.7M params)."""
    def __init__(self, horizon=12, n_quantiles=3, hidden=192, num_layers=3):
        super().__init__()
        self.revin = RevIN()
        self.horizon = horizon
        self.n_quantiles = n_quantiles
        self.gru = nn.GRU(1, hidden, num_layers=num_layers, batch_first=True, dropout=0.2, bidirectional=True)
        d = hidden * 2
        self.attn = nn.MultiheadAttention(d, num_heads=6, dropout=0.15, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(d * 2, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, horizon * n_quantiles),
        )

    def forward(self, x):
        x_norm, mean, std = self.revin.normalize(x)
        h, _ = self.gru(x_norm)
        attn_out, _ = self.attn(h, h, h)
        h = self.norm(h + attn_out)
        feat = torch.cat([h[:, -1, :], h.mean(dim=1)], dim=-1)
        out = self.head(feat).view(x.size(0), self.horizon, self.n_quantiles)
        return out * std + mean


class CausalResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.15):
        super().__init__()
        self.pad = 2 * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.pad(x, (self.pad, 0))
        h = self.drop(F.gelu(self.bn1(self.conv1(h))))
        h = F.pad(h, (self.pad, 0))
        h = self.drop(F.gelu(self.bn2(self.conv2(h))))
        return x + h


class DeepResTCN(nn.Module):
    """5-Block Dilated Causal Residual TCN (~1.2M params)."""
    def __init__(self, horizon=12, n_quantiles=3, channels=192):
        super().__init__()
        self.revin = RevIN()
        self.horizon = horizon
        self.n_quantiles = n_quantiles
        self.stem = nn.Conv1d(1, channels, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(*[CausalResBlock(channels, dilation=2**i) for i in range(5)])
        self.head = nn.Sequential(
            nn.Linear(channels * 2, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, horizon * n_quantiles),
        )

    def forward(self, x):
        x_norm, mean, std = self.revin.normalize(x)
        h = self.blocks(self.stem(x_norm.transpose(1, 2)))
        feat = torch.cat([h[:, :, -1], h.mean(dim=-1)], dim=-1)
        out = self.head(feat).view(x.size(0), self.horizon, self.n_quantiles)
        return out * std + mean


class ClinicalCompositeQuantileLoss(nn.Module):
    """Multi-Quantile + Event-Aware Clinical Margin + Smoothness Loss."""
    def __init__(self, quantiles=(0.1, 0.5, 0.9), scale=400.0, hypo_thr=70.0, hyper_thr=250.0):
        super().__init__()
        self.quantiles = quantiles
        self.hypo_s = hypo_thr / scale
        self.hyper_s = hyper_thr / scale
        self.margin_s = 5.0 / scale

    def forward(self, preds, target):
        q_loss = 0.0
        for i, q in enumerate(self.quantiles):
            e = target - preds[:, :, i]
            q_loss = q_loss + torch.mean(torch.maximum(q * e, (q - 1.0) * e))
        q_loss = q_loss / len(self.quantiles)

        cross = F.relu(preds[:, :, 0] - preds[:, :, 1]).mean() + F.relu(preds[:, :, 1] - preds[:, :, 2]).mean()

        med = preds[:, :, 1]
        hypo_mask = (target < self.hypo_s).float()
        hyper_mask = (target > self.hyper_s).float()
        normo_mask = 1.0 - hypo_mask - hyper_mask

        l_hypo = 2.0 * F.relu(med - target - self.margin_s) * hypo_mask
        l_hyper = F.relu(target - med - self.margin_s) * hyper_mask
        l_normo = F.relu(torch.abs(med - target) - self.margin_s) * normo_mask
        event_loss = (l_hypo + l_hyper + l_normo).mean()

        smooth_loss = F.mse_loss(med[:, 1:] - med[:, :-1], target[:, 1:] - target[:, :-1])

        return q_loss + 0.15 * cross + 0.45 * event_loss + 0.20 * smooth_loss
