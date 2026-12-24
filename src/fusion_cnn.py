"""The dual-view CNN with the same information as the BiLSTM: it also reads the four
diagnostic views and the measured values, so the two networks can be compared fairly."""
import numpy as np
import torch
import torch.nn as nn
from pipeline import DualViewCNN, extract_local_view


class FusionCNN(DualViewCNN):
    def __init__(self, n_scalars=8, dropout=0.4):
        super().__init__()
        self.view_enc = nn.Sequential(
            nn.Conv1d(4, 32, 7, padding=3), nn.BatchNorm1d(32), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.GELU(), nn.AdaptiveMaxPool1d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(192 + 64 + n_scalars, 64), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(64, 2))

    def forward(self, xg, xl, views, scalars):
        z = torch.cat([self.global_enc(xg), self.local_enc(xl)], 1)
        return self.head(torch.cat([z * self.attn(z), self.view_enc(views), scalars], 1))


def cnn_scale(v):
    v = v - np.median(v)
    return (v / max(abs(v.min()), 1e-6)).astype(np.float32)


def inputs(flux, views, scalars, durfrac):
    local = np.stack([cnn_scale(extract_local_view(f, width=float(np.clip(4 * d, .01, 1)))) for f, d in zip(flux, durfrac)])
    return np.stack([cnn_scale(f) for f in flux])[:, None], local[:, None], views, scalars


def augment(xg, xl, v, s):
    """Noise, and the same random time reversal for every view of a star."""
    flip = (torch.rand(len(s), device=s.device) < .5)[:, None, None]
    return (*[torch.where(flip, x.flip(-1), x) + torch.randn_like(x) * .03 for x in (xg, xl, v)], s)
