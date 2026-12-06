"""v2: margin-qualified validation accuracy for fixed-epoch board nets (digits d1s1b-d1s5b, MNIST mn1b-mn3b). Test set not touched."""
import json, numpy as np, d1rtl, dgray as d
from fasthw_f import predict_f
EV = 2
out = {}
XV = d.Xg(4)[d.va]; yv = d.y[d.va]
acc, macc = [], []
for s in range(1, 6):
    d1rtl.SEED = s; net = d1rtl.make_net(); flat = np.array(json.load(open(f'fpga_runs/d1s{s}b/expected.json'))['final'])
    _, M = predict_f(net, flat, XV); o = M.astype(float).copy(); tr = o[np.arange(len(yv)), yv].copy(); o[np.arange(len(yv)), yv] = -1e9; G = tr - o.max(1)
    a = float((M.argmax(1) == yv).mean()); m = float((G >= EV).mean()); acc.append(a); macc.append(m)
    print('digits seed', s, 'val acc %.4f  margin-acc(G>=2) %.4f' % (a, m), flush=True)
out['digits'] = dict(acc=acc, macc=macc)
print('digits mean acc %.2f +- %.2f, margin-acc %.2f +- %.2f' % (np.mean(acc)*100, np.std(acc, ddof=1)*100, np.mean(macc)*100, np.std(macc, ddof=1)*100))
import mn_rtl, mnist_size as MS
from race_judge import out_times
X, y = MS.load(); va = np.arange(50000, 60000); yy = y[va]
res = []
for tag in ('mn1b', 'mn2b', 'mn3b'):
    e = json.load(open(f'fpga_runs/{tag}/expected.json')); mn_rtl.SEED = e.get('seed', 1); net = mn_rtl.make_net()
    TT = [out_times(net, np.array(e['classes'][str(k)]['final']), X[va]) for k in range(10)]
    TY = np.stack([t[:, 0::2] for t in TT], 1); TN = np.stack([t[:, 1::2] for t in TT], 1)
    S = (TN - TY).sum(2); ms = float((S.argmax(1) == yy).mean())
    o = S.astype(float).copy(); tr = o[np.arange(len(yy)), yy].copy(); o[np.arange(len(yy)), yy] = -1e9; G = tr - o.max(1); msm = float((G >= EV).mean())
    def vote(sc):
        cand = sc == sc.max(1, keepdims=True); return float((np.where(cand, np.arange(10)[None, :], 99).argmin(1) == yy).mean())
    pv = vote((TY < TN).sum(2)); pvm = vote(((TN - TY) >= EV).sum(2))
    res.append((ms, msm, pv, pvm)); print(tag, 'val margin-sum %.4f (lead>=2: %.4f) | pair-vote %.4f (pairs counted only with margin>=2: %.4f)' % (ms, msm, pv, pvm), flush=True)
out['mnist'] = res
json.dump(out, open('v2_margacc.json', 'w'))
