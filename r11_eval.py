"""R11: board dump vs simulator for mn2b/mn3b, then val (margin-sum, pair-vote) and the one-time official test evaluation."""
import sys, json, numpy as np, mn_rtl, mnist_size as M
from race_judge import out_times
def idx(p, off): return np.frombuffer(open(p, 'rb').read(), np.uint8)[off:]
Xt = idx('/tmp/mnist_x/t10k-images-idx3-ubyte', 16).reshape(-1, 28, 28).astype(np.int64)
yt = idx('/tmp/mnist_x/t10k-labels-idx1-ubyte', 8).astype(np.int64)
XT = 100000 + 400 + np.minimum(np.floor(Xt.reshape(-1, 14, 2, 14, 2).mean((2, 4)) / 16), 15).astype(np.int64).reshape(-1, 196)
X, y = M.load(); va = np.arange(50000, 60000)
def judges(TY, TN, yy):
    ms = float(((TN - TY).sum(2).argmax(1) == yy).mean()); sc = (TY < TN).sum(2); cand = sc == sc.max(1, keepdims=True)
    return round(ms, 4), round(float((np.where(cand, np.arange(10)[None, :], 99).argmin(1) == yy).mean()), 4)
res = {}
for tag in sys.argv[1:]:
    e = json.load(open(f'fpga_runs/{tag}/expected.json')); mn_rtl.SEED = e['seed']; net = mn_rtl.make_net()
    L = open(f'./fpga_runs/{tag}/dump.txt').read().split('\n')
    finals, rows = [], []
    for k in range(10):
        S = [l for l in L if l.startswith(f'S {k} ')][0]; v = int(S.split()[2], 16)
        hits, ep, ncyc = (v >> 8) & 0x1fff, (v >> 21) & 0x7ff, (v >> 33) & 0xffffffff
        D = np.array([int(l.split()[3], 16) & 0xff for l in L if l.startswith(f'D {k} ')])[::-1]
        ex = e['classes'][str(k)]; m = int((D == np.array(ex['final'])).sum())
        rows.append(dict(k=k, match=m, n=len(D), ep=ep, hits=hits, exp=(ex['stop_ep'], ex['hits']), sec=round(ncyc / 25e6, 2)))
        finals.append(D)
    def T(XX):
        TT = [out_times(net, f, XX) for f in finals]; return np.stack([t[:, 0::2] for t in TT], 1), np.stack([t[:, 1::2] for t in TT], 1)
    vy, vn = T(X[va]); ty, tn = T(XT)
    res[tag] = dict(bitexact=sum(r['match'] == r['n'] and r['ep'] == r['exp'][0] and r['hits'] == r['exp'][1] for r in rows),
                    train_sec=sum(r['sec'] for r in rows), val=judges(vy, vn, y[va]), test=judges(ty, tn, yt), rows=rows)
    print(tag, {q: res[tag][q] for q in ('bitexact', 'train_sec', 'val', 'test')}, flush=True)
json.dump(res, open('r11_results.json', 'w'), indent=1)
