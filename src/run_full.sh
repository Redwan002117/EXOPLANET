#!/bin/bash
# Full experiment on every usable Kepler star. Safe to restart: finished folds are skipped.
#   bash src/run_full.sh [parallel processes, default 4]
D=data/kepler_full.npz; O=results/cv_full; L=data/logs/full; mkdir -p $O $L
python -u src/build_dataset.py --per-class 4000 --threads 14 --out $D > $L/build.log 2>&1 || { echo "BUILD FAILED"; tail -5 $L/build.log; exit 1; }
python - <<'P' || exit 1
import numpy as np
z = np.load('data/kepler_full.npz'); y = z['y']; s = z['scalars']
print(len(y), 'stars,', int(y.sum()), 'planets,', int((y == 0).sum()), 'false positives')
assert s.shape[1] == 8 and np.isfinite(s).all() and np.isfinite(z['views']).all() and np.isfinite(z['flux']).all() and len(set(z['ids'])) == len(y)
P
one() { [ -f "$3/$1__$2.npz" ] || python -W ignore src/evaluate_models.py --model "$1" --folds "$2" --threads 2 --data "$4" --out "$3" > "$5/$1_$2.log" 2>&1 || echo "FAILED $1 fold $2"; }
export -f one
# headline models first, then the ablation study
for m in xgb_fixed xgb_full rf_fixed oe_full nb_cnn full_no_oe oe_plus oe_star oe_centroid oe_bilstm no_secondary no_odd_even primary_only oe_cnn xgb_plus xgb_star xgb_centroid; do
  for f in 0 1 2 3 4; do echo $m $f; done
done | xargs -P "${1:-4}" -L1 bash -c 'one "$0" "$1" '"$O $D $L"
python -W ignore src/evaluate_models.py --report --out $O
