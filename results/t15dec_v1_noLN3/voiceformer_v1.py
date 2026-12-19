"""PyTorch port of the T15 brain-to-voice decoder (Wairagkar et al. 2025, Nature;
third_party/brain-to-voice-2025/models/brain2voice.py + configs/config.yaml), used with the same
architecture and training recipe on every dataset in this project.

Architecture
  input window of neural features [B, Tw, C]
  -> average pooling in time (T15: 10 ms -> 20 ms, 60 -> 30 steps; here `pool` per dataset)
  -> recording-specific embedding: Dense 512 ReLU, Dense 128 ReLU  (T15: one per session)
  -> + sinusoidal positional encoding (T15's exact formula)
  -> 8 pre-LN transformer encoder blocks: multi-head self-attention (4 heads, key_dim 128,
     dropout 0.5), FFN Dense 256 ReLU -> Dense 128 ReLU (dropout 0.5), plus T15's extra residual
     from the previous block's input
  -> LayerNorm -> average over time -> Dense 1024 ReLU -> Dense 512 ReLU -> linear output
  One output vector per window: the decoder predicts the current frame from its window.

Training recipe (config.yaml)
  Huber loss (delta 1.35) for regression; Adam lr 5e-4, betas (0.9, 0.98), eps 1e-9; batch 1024;
  15 epochs with the best-validation checkpoint kept; augmentation of 3 of every 4 training examples
  (T15 adds 3 augmented copies per trial): Gaussian noise sd 1.2, per-channel constant offset sd 0.6,
  cumulative (random-walk) noise sd 0.02 per step. Batches are drawn from one recording at a time.
Compute: bf16 autocast + TF32 matmuls (speed only; the model and recipe are unchanged).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

D_MODEL, N_HEADS, KEY_DIM, N_BLOCKS, DROPOUT = 128, 4, 128, 8, 0.5
EMB1, MLP = 512, (1024, 512)
LR, BETAS, EPS, BATCH, EPOCHS, HUBER_DELTA = 5e-4, (0.9, 0.98), 1e-9, 1024, 15, 1.35
AUG = dict(p=0.75, gauss=1.2, offset=0.6, cumul=0.02)


def positional_encoding(n, d):
    """T15's formula: sin(pos / 10000^(2i/d)) for even i, cos(...) for odd i (i = feature index)."""
    pos = np.arange(n)[:, None]
    i = np.arange(d)[None]
    ang = pos / (10000 ** (2 * i / d))
    pe = np.where(i % 2 == 0, np.sin(ang), np.cos(ang))
    return torch.tensor(pe, dtype=torch.float32)


class MHA(nn.Module):
    """Keras MultiHeadAttention(key_dim=128, num_heads=4): every head projects to 128 dims."""

    def __init__(self):
        super().__init__()
        self.q = nn.Linear(D_MODEL, N_HEADS * KEY_DIM)
        self.k = nn.Linear(D_MODEL, N_HEADS * KEY_DIM)
        self.v = nn.Linear(D_MODEL, N_HEADS * KEY_DIM)
        self.o = nn.Linear(N_HEADS * KEY_DIM, D_MODEL)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (f(x).view(b, t, N_HEADS, KEY_DIM).transpose(1, 2) for f in (self.q, self.k, self.v))
        h = F.scaled_dot_product_attention(q, k, v, dropout_p=DROPOUT if self.training else 0.0)
        return self.o(h.transpose(1, 2).reshape(b, t, N_HEADS * KEY_DIM))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL, eps=1e-6)
        self.att = MHA()
        self.ln2 = nn.LayerNorm(D_MODEL, eps=1e-6)
        self.ff1 = nn.Linear(D_MODEL, 2 * D_MODEL)
        self.ff2 = nn.Linear(2 * D_MODEL, D_MODEL)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x):
        res = self.drop(self.att(self.ln1(x))) + x
        h = self.drop(F.relu(self.ff1(self.ln2(res))))
        h = self.drop(F.relu(self.ff2(h)))
        return h + res


class Voiceformer(nn.Module):
    def __init__(self, in_channels, n_out, n_steps, pool=1):
        """in_channels: list with the channel count of each recording (one embedding each).
        n_steps: window length in input frames (before pooling)."""
        super().__init__()
        self.pool = pool
        self.emb = nn.ModuleList([nn.Sequential(nn.Linear(c, EMB1), nn.ReLU(), nn.Linear(EMB1, D_MODEL), nn.ReLU())
                                  for c in in_channels])
        self.register_buffer("pe", positional_encoding(n_steps // pool, D_MODEL))
        self.blocks = nn.ModuleList([Block() for _ in range(N_BLOCKS)])
        self.ln = nn.LayerNorm(D_MODEL, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(D_MODEL, MLP[0]), nn.ReLU(), nn.Linear(MLP[0], MLP[1]), nn.ReLU(),
                                 nn.Linear(MLP[1], n_out))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))   # used only by a contrastive loss

    def forward(self, x, rec=0):
        """x [B, Tw, C_rec] -> [B, n_out] (float32)"""
        if self.pool > 1:
            t = x.shape[1] // self.pool * self.pool
            x = F.avg_pool1d(x[:, :t].transpose(1, 2), self.pool, self.pool).transpose(1, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.emb[rec](x) + self.pe
            outs = [x]
            for i, blk in enumerate(self.blocks):
                if i > 0:
                    x = x + outs[i - 1]
                x = blk(x)
                outs.append(x)
            out = self.mlp(self.ln(x).mean(1))
        return out.float()


def augment(x, p=AUG["p"]):
    """T15 augmentation on standardised windows x [B, Tw, C] (applied to a fraction p of the batch)."""
    b, t, c = x.shape
    noise = (torch.randn_like(x) * AUG["gauss"]
             + torch.randn(b, 1, c, device=x.device) * AUG["offset"]
             + torch.cumsum(torch.randn(b, t, 1, device=x.device) * AUG["cumul"], dim=1))
    keep = (torch.rand(b, 1, 1, device=x.device) < p).float()
    return x + keep * noise


def make_optimizer(model):
    return torch.optim.Adam(model.parameters(), lr=LR, betas=BETAS, eps=EPS)


def huber(p, y):
    return F.huber_loss(p, y, delta=HUBER_DELTA)
