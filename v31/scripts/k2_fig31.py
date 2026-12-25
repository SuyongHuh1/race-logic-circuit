"""K2 (f): fig_emergence regenerated for v3.0 on the board-verified digits net dv31s1 (seed 1), v3.1 stride order (ORDPAD=1). Writes r6_data_v3.json, r6b_v3.json."""
import sys, os, json, copy, importlib.util
os.environ['SNAP'] = '1'; os.environ['ORDPAD'] = '1'
_argv = sys.argv; sys.argv = [_argv[0], 'dH_base', '/dev/null']
spec = importlib.util.spec_from_file_location('s3d21', './v3/s3d21.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sys.argv = _argv; os.environ['SNAP'] = '1'
sys.path.insert(0, '.'); os.chdir('.')
import numpy as np, d1rtl, dgray as d
from golden import GoldenNet
from fasthw_q15 import train_fast
from fasthw_f import _forward, predict_f
from r6_emerge import trace, mats, EPS
X, Y = d1rtl.data(); Xv = d.Xg(4)[d.va]; yv = d.y[d.va]; Iv = d.I[d.va]
net = GoldenNet(64, 10, [80, 60], seed=1, skip=False, disjoint_out='all', out_fan_in=12, out_theta=3)
init = np.concatenate([np.asarray(x) for x in net.dly])
r = train_fast(copy.deepcopy(net), X, Y, d1rtl.EP, rmode=0, order=1, margin=6)
final = np.array(r['final']); board = json.load(open('fpga_runs/dv31s1/expected.json'))['final']
assert list(final) == board, 'must equal the board-verified dv3s1 delays'
def flat_of(S):
    return np.concatenate([S[c, :len(net.src[c])] for c in range(net.n_cells)])
snaps = [('init', init)] + [(f'ep{e + 1}', final if e == EPS[-1] else flat_of(r['snaps'][e + 1])) for e in EPS]
nin = net.n_bits_in
out = dict(epochs=[0] + [e + 1 for e in EPS], val=[], maps=[], top90=[], jacc=[], used=[], layer_sizes=[len(l) for l in net.layer_nodes], nsrc=net.n_src)
for name, flat in snaps:
    src, dly, fan, F = mats(net, flat)
    edge, root = trace(X, nin, net.n_src, net.n_cells, src, fan, np.array(net.theta, np.int64), dly, np.array(net.out_nodes, np.int64), net.n_bits_out)
    p, _ = predict_f(net, flat, Xv); out['val'].append(float((p == yv).mean()))
    M = np.zeros((10, 64))
    for k in range(10):
        rk = root[:, k]
        for px in range(64): M[k, px] = ((rk == 2 * px).sum() - (rk == 2 * px + 1).sum()) / len(rk)
    out['maps'].append((M - M.mean(0)).tolist())
    cnt = np.bincount(edge[edge >= 0].ravel(), minlength=net.n_cells * F); srt = np.sort(cnt)[::-1]; cum = np.cumsum(srt) / srt.sum()
    out['top90'].append(int(np.searchsorted(cum, 0.9) + 1)); out['used'].append(int((cnt > 0).sum()))
    sets = [set(edge[:, k][edge[:, k] >= 0].ravel()) for k in range(10)]
    out['jacc'].append(float(np.mean([len(sets[a] & sets[b]) / len(sets[a] | sets[b]) for a in range(10) for b in range(a + 1, 10)])))
    if name in ('init', 'ep1000'):
        out['graph_' + name] = [[int(src[c, e]), int(net.n_src + c), int(cnt[c * F + e])] for c in range(net.n_cells) for e in range(fan[c])]
    print(name, 'val %.3f' % out['val'][-1], 'top90 %d' % out['top90'][-1], 'used', out['used'][-1], 'jacc %.3f' % out['jacc'][-1], flush=True)
out['out_nodes'] = [int(x) for x in net.out_nodes]; out['total_edges'] = int(sum(len(s) for s in net.src))
json.dump(out, open('v31/results/r6_data_v31.json', 'w'))
# ---- r6b part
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
i = max(cand, key=lambda i: lead(M1)[i]); ON = net.out_nodes
b = dict(idx=int(i), label=int(yv[i]), img=Iv[i].tolist(), lead0=lead(M0), lead1=lead(M1), acc0=float((p0 == yv).mean()), acc1=float((p1 == yv).mean()))
for nm, flat in (('init', init), ('final', final)):
    t, *_ = times(flat, Xv[i]); b['t_' + nm] = [[int(t[ON[2 * k]]), int(t[ON[2 * k + 1]])] for k in range(10)]
k = int(yv[i]); b['roots_yes'] = roots(final, Xv[i], ON[2 * k]).tolist(); b['roots_no'] = roots(final, Xv[i], ON[2 * k + 1]).tolist()
json.dump(b, open('v31/results/r6b_v31.json', 'w')); print('r6b', b['idx'], b['label'], b['acc0'], b['acc1'])
