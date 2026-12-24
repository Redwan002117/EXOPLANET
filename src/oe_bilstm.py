"""Odd-Even BiLSTM: a bidirectional LSTM that compares transits with each other.

A plain BiLSTM reads one folded curve, in which odd and even transits have already
been averaged together, so it cannot see the two classic signs of an eclipsing
binary. Here ONE shared BiLSTM reads four aligned views (transit_views.py) and the
classifier receives:

    shape      encoding of the primary transit        (flat-bottomed or V-shaped?)
    mismatch   |encoding(odd) - encoding(even)|       (two different eclipses?)
    secondary  encoding of the opposite side of orbit (does the companion shine?)

The absolute difference makes the result independent of which transit is called
"odd", and sharing the weights keeps the network small (about 15,500 parameters).
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BiLSTMEncoder(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.rnn = nn.LSTM(2, hidden, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(2 * hidden, 1)
        self.out_dim = 2 * hidden

    def forward(self, x):                                   # x: (N, T)
        pos = torch.linspace(-1, 1, x.size(1), device=x.device).expand_as(x)
        h, _ = self.rnn(torch.stack([x, pos], dim=-1))      # (N, T, 2*hidden)
        w = torch.softmax(self.attn(h).squeeze(-1), dim=1)  # (N, T)
        return (h * w.unsqueeze(-1)).sum(1), w


class ConvEncoder(nn.Module):
    """Drop-in CNN replacement, used only as a control in the ablation."""
    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, hidden, 7, padding=3), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(hidden, 2 * hidden, 5, padding=2), nn.GELU(), nn.AdaptiveMaxPool1d(1))
        self.out_dim = 2 * hidden

    def forward(self, x):
        pos = torch.linspace(-1, 1, x.size(1), device=x.device).expand_as(x)
        return self.net(torch.stack([x, pos], dim=1)).squeeze(-1), None


class OddEvenBiLSTM(nn.Module):
    """use_* switches turn single ideas off for the ablation study."""
    def __init__(self, hidden=32, dropout=0.3, use_odd_even=True, use_secondary=True,
                 encoder=BiLSTMEncoder, n_scalars=0):
        super().__init__()
        self.enc = encoder(hidden)
        self.use_odd_even, self.use_secondary = use_odd_even, use_secondary
        d = self.enc.out_dim * (1 + use_odd_even + use_secondary) + n_scalars
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 32), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(32, 2))

    def forward(self, v, scalars=None):                     # v: (N, 4, T)
        parts = [self.enc(v[:, 0])[0]]
        if self.use_odd_even:
            parts.append((self.enc(v[:, 1])[0] - self.enc(v[:, 2])[0]).abs())
        if self.use_secondary:
            parts.append(self.enc(v[:, 3])[0])
        if scalars is not None:                             # depth, period, duration
            parts.append(scalars)
        return self.head(torch.cat(parts, dim=1))

    @torch.no_grad()
    def attention(self, v):
        """Attention over each view, (N, 4, T): the recurrent analogue of Grad-CAM."""
        self.eval()
        return torch.stack([self.enc(v[:, i])[1] for i in range(4)], dim=1)


def augment_views(v, *rest):
    """Noise plus random time reversal (a transit looks the same played backwards)."""
    v = v + torch.randn_like(v) * 0.03
    flip = torch.rand(len(v), device=v.device) < 0.5
    return (torch.where(flip[:, None, None], v.flip(-1), v), *rest)


def predict(model, *X, batch=128):
    dev = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        return np.concatenate([
            torch.softmax(model(*[torch.as_tensor(x[i:i + batch]).to(dev) for x in X]), 1)[:, 1].cpu().numpy()
            for i in range(0, len(X[0]), batch)])


def fit(model, X, y, tr, val, augment=None, epochs=80, patience=15, lr=2e-3,
        batch=32, seed=0, device='cpu', weight_decay=1e-3):
    """Train on tr, keep the weights with the lowest loss on val. The test set is
    never seen here. X is a tuple of float32 arrays, one per model input."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model.to(device)
    yt = torch.as_tensor(np.asarray(y), dtype=torch.long)
    w = torch.tensor([len(tr) / (2 * max((y[tr] == c).sum(), 1)) for c in (0, 1)],
                     dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, state, wait, hist = np.inf, copy.deepcopy(model.state_dict()), 0, []
    for ep in range(epochs):
        model.train()
        order, total = rng.permutation(tr), 0.0
        for i in range(0, len(order), batch):
            b = order[i:i + batch]
            if len(b) < 2:
                continue                                    # BatchNorm needs two samples
            xb = [torch.as_tensor(x[b]).to(device) for x in X]
            if augment:
                xb = augment(*xb)
            loss = F.cross_entropy(model(*xb), yt[b].to(device), weight=w)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); total += loss.item() * len(b)
        p = np.clip(predict(model, *[x[val] for x in X]), 1e-6, 1 - 1e-6)
        vl = float(-np.mean(np.where(y[val] == 1, np.log(p), np.log(1 - p))))
        hist.append({'epoch': ep + 1, 'train_loss': total / len(tr), 'val_loss': vl})
        if vl < best:
            best, state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    return model, hist
