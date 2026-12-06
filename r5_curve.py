"""R5 recovery curve (pre-registered, doc T): digits seeds 1-5, dead/stuck 10%/20%, val acc every 5 epochs of the 200-epoch repair."""
import json, copy, numpy as np
from multiprocessing import Pool
import fault, dgray as d
from fasthw_f import train_fast, predict_f
SN = list(range(4, 200, 5))
def acc(net, f, dv): p, _ = predict_f(net, f, fault.X[d.va], None, dv); return float((p == d.y[d.va]).mean())
def job(a):
    s, kind, frac = a; rs = np.random.default_rng(1000 * s + int(frac * 100) + (0 if kind == 'dead' else 7))
    net = fault.mk(s); clean = train_fast(copy.deepcopy(net), fault.X[d.tr], fault.Ytr, 1000)['final']
    if kind == 'none':
        r = train_fast(copy.deepcopy(net), fault.X[d.tr], fault.Ytr, 200, dly0=clean, snap_eps=SN)
        return dict(seed=s, kind=kind, frac=0, a0=acc(net, clean, None), curve=[acc(net, f, None) for f in r['snaps']])
    xl, frz, vals = fault.masks(net, kind, frac, rs); dv = fault.masks.dead
    fA = clean if vals is None else fault.apply_vals(net, clean, vals)
    r = train_fast(copy.deepcopy(net), fault.X[d.tr], fault.Ytr, 200, frz=frz, dly0=fA, dead=dv, snap_eps=SN)
    return dict(seed=s, kind=kind, frac=frac, a0=acc(net, fA, dv), curve=[acc(net, f, dv) for f in r['snaps']])
if __name__ == '__main__':
    jobs = [(s, k, f) for s in range(1, 6) for k, f in (('none', 0), ('dead', .1), ('dead', .2), ('stuck', .1), ('stuck', .2))]
    with Pool(1) as p:
        R = list(p.imap_unordered(job, jobs))
    json.dump(dict(epochs=[e + 1 for e in SN], runs=R), open('r5_curve.json', 'w')); print('done')
