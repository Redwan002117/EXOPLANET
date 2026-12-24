"""How much does the score grow with more stars? Same locked 20% test set throughout.

    python src/learning_curve.py --data data/kepler_full.npz
"""
import argparse, json, os
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import oe_bilstm as oe

ap = argparse.ArgumentParser()
ap.add_argument('--data', default='data/kepler_full.npz'); ap.add_argument('--threads', type=int, default=6); ap.add_argument('--out', default='results/cv_full')
ap.add_argument('--sizes', type=int, nargs='+', default=[300, 600, 1200, 2400, 10 ** 9])
ap.add_argument('--seeds', type=int, default=2); ap.add_argument('--epochs', type=int, default=80)
a = ap.parse_args()
torch.set_num_threads(a.threads)
z = np.load(a.data); y = z['y']; X = (z['views'], z['scalars']); F = np.hstack([X[0].reshape(len(y), -1), X[1]])
dev, test = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=0)
print(f'{len(y)} stars, {y.sum()} planets; test {len(test)}')
rows = []
for n in a.sizes:
    n = min(n, len(dev))
    if rows and rows[-1]['stars'] == n:
        continue
    out = []
    for s in range(a.seeds):
        idx = dev if n == len(dev) else train_test_split(dev, train_size=n, stratify=y[dev], random_state=s)[0]
        tr, val = train_test_split(idx, test_size=.15, stratify=y[idx], random_state=s)
        torch.manual_seed(s)
        m, _ = oe.fit(oe.OddEvenBiLSTM(n_scalars=X[1].shape[1]), X, y, tr, val, augment=oe.augment_views, seed=s, epochs=a.epochs)
        p = oe.predict(m, *[x[test] for x in X])
        g = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=.03, subsample=.8, colsample_bytree=.5,
                          random_state=s, n_jobs=a.threads).fit(F[idx], y[idx]).predict_proba(F[test])[:, 1]
        out.append([roc_auc_score(y[test], q) for q in (p, g, (p + g) / 2)])
    m, d = np.mean(out, 0), np.std(out, 0)
    rows.append(dict(stars=n, bilstm=m[0], xgb=m[1], average=m[2], sd=d.tolist()))
    print(f'{n:>5} stars: BiLSTM {m[0]:.4f}  XGBoost {m[1]:.4f}  average {m[2]:.4f}', flush=True)
os.makedirs(a.out, exist_ok=True)
json.dump(rows, open(f'{a.out}/learning_curve.json', 'w'), indent=1)
