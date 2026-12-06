"""MLP members for the ensemble-headroom tests (same grid/seeds as r10_diag.mlp). usage: ext_mlp.py d|m h ntr tag"""
import sys, numpy as np
sys.path.insert(0, '.')
import r10_diag as R, dgray as d
task, h, ntr, tag = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
if task == 'd':
    Ld = np.asarray(d.I) / 15.0; P, S, cfg = R.mlp(Ld[d.tr], d.y[d.tr], (Ld[d.va], d.y[d.va]), h, range(100, 107))
else:
    X, y, tr, va = R.X, R.y, R.tr, R.va; tr2 = tr[:ntr]; Lm = (X % 100) / 15.0
    P, S, cfg = R.mlp(Lm[tr2], y[tr2], (Lm[va], y[va]), h, range(100, 107))
np.savez(f'./v3/ext_mlp_{tag}.npz', p=np.array(P), s=np.array(S)); print(tag, cfg)
