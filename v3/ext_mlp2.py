"""MLP members for the headroom confirmatory study: one hyper-parameter search per condition (as r10_diag.mlp), then 21 members (seeds 600-620 = 3 sets of 7).
usage: ext_mlp2.py d|m h ntr tag"""
import sys, numpy as np
sys.path.insert(0, '.')
import r10_diag as R, dgray as d
task, h, ntr, tag = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
if task == 'd':
    Ld = np.asarray(d.I) / 15.0; P, S, cfg = R.mlp(Ld[d.tr], d.y[d.tr], (Ld[d.va], d.y[d.va]), h, range(600, 621))
else:
    tr2 = R.tr[:ntr]; Lm = (R.X % 100) / 15.0
    P, S, cfg = R.mlp(Lm[tr2], R.y[tr2], (Lm[R.va], R.y[R.va]), h, range(600, 621))
np.savez(f'./v3/h4_mlp_{tag}.npz', p=np.array(P), s=np.array(S)); print(tag, cfg, flush=True)
