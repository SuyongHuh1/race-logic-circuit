"""R6 v2 data: race raster for one validation image, decision lead distribution, firing-tree root pixels."""
import json, copy, numpy as np
import d1rtl, dgray as d
from fasthw_f import train_fast, _forward, predict_f
from r6_emerge import mats, EPS
X, Y = d1rtl.data(); net = d1rtl.make_net(); Xv = d.Xg(4)[d.va]; yv = d.y[d.va]; Iv = d.I[d.va]
init = np.concatenate([np.asarray(x) for x in net.dly])
r = train_fast(copy.deepcopy(net), X, Y, 1000, snap_eps=EPS)
final = r['final']
def times(flat, x):
    src, dly, fan, F = mats(net, flat); nc = net.n_cells
    t = np.zeros(net.n_src + nc, np.int64); cause = np.zeros(nc, np.int64); a = np.zeros(F, np.int64); arr = np.zeros((nc, F), np.int64)
    _forward(np.asarray(x[None], np.int64), 0, 64, net.n_src, nc, src, fan, np.array(net.theta, np.int64), dly,
             np.ones(nc, np.uint64), 0, 0, t, cause, a, arr, np.zeros((nc, F), np.int64), np.ones(nc, np.uint64), np.zeros(nc, np.int64))
    return t, arr, src, fan
def roots(flat, x, node):
    t, arr, src, fan = times(flat, x); R = np.zeros(net.n_src); st = [(node, 1.0)]
    while st:
        nd, w = st.pop()
        if nd < net.n_src: R[nd] += w; continue
        c = nd - net.n_src; th = net.theta[c]; es = [e for e in range(fan[c]) if arr[c, e] <= t[nd]][:th]
        for e in es: st.append((src[c, e], w / len(es)))
    return R
_, M0 = predict_f(net, init, Xv); p1, M1 = predict_f(net, final, Xv); p0 = M0.argmax(1)
def lead(M): o = M.copy(); tr = o[np.arange(len(yv)), yv].copy(); o[np.arange(len(yv)), yv] = -10**9; return (tr - o.max(1)).tolist()
cand = [i for i in range(len(yv)) if p1[i] == yv[i] and p0[i] != yv[i]]
i = max(cand, key=lambda i: lead(M1)[i])  # clearest correct decision among images wrong before learning
ON = net.out_nodes
out = dict(idx=int(i), label=int(yv[i]), img=Iv[i].tolist(), lead0=lead(M0), lead1=lead(M1),
           acc0=float((p0 == yv).mean()), acc1=float((p1 == yv).mean()))
for nm, flat in (('init', init), ('final', final)):
    t, *_ = times(flat, Xv[i])
    out['t_' + nm] = [[int(t[ON[2 * k]]), int(t[ON[2 * k + 1]])] for k in range(10)]
k = int(yv[i]); Ry = roots(final, Xv[i], ON[2 * k]); Rn = roots(final, Xv[i], ON[2 * k + 1])
out['roots_yes'] = Ry.tolist(); out['roots_no'] = Rn.tolist()
json.dump(out, open('r6b.json', 'w'))
print('idx', i, 'label', k, 'acc', out['acc0'], out['acc1'], 'yes roots', np.nonzero(Ry)[0], 'no roots', np.nonzero(Rn)[0])
print('t_init', out['t_init']); print('t_final', out['t_final'])
