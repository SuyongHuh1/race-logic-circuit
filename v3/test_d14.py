"""ONE-TIME test-set evaluation of the D14 configuration (run only after board dumps confirm bit-exact delays).
digits: 500 held-out test images, seeds 1-5 (d14s1..5). MNIST: official 10k test set, seeds 1-3 (m14s1..3, 10 class boards each).
env: THETA=2,3 (net construction must match the boards)."""
import sys, json, numpy as np
sys.path.insert(0, '.')
import dgray as d, mn_rtl, mnist_size as M
from golden import GoldenNet
from digits import predict
from race_judge import out_times
out = {}
Xg = d.Xg(4); acc = []; macc = []
for s in range(1, 6):
    e = json.load(open(f'fpga_runs/d14s{s}/expected.json'))
    net = GoldenNet(64, 10, [96, 60], seed=s, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4)
    p, Mg = predict(net, np.array(e['final']), Xg[d.te]); yt = d.y[d.te]
    o = Mg.astype(float).copy(); tr = o[np.arange(len(yt)), yt].copy(); o[np.arange(len(yt)), yt] = -1e9
    acc.append(float((p == yt).mean())); macc.append(float((tr - o.max(1) >= 2).mean()))
out['digits_test'] = dict(n=len(d.te), per_seed=[round(a, 4) for a in acc], mean=round(float(np.mean(acc)), 4), std=round(float(np.std(acc, ddof=1)), 4),
                          margin_acc_per_seed=[round(a, 4) for a in macc], margin_acc_mean=round(float(np.mean(macc)), 4))
def idx(p, off): return np.frombuffer(open(p, 'rb').read(), np.uint8)[off:]
Xt = idx('/tmp/mnist_x/t10k-images-idx3-ubyte', 16).reshape(-1, 28, 28).astype(np.int64)
yt = idx('/tmp/mnist_x/t10k-labels-idx1-ubyte', 8).astype(np.int64)
Lt = np.minimum(np.floor(Xt.reshape(-1, 14, 2, 14, 2).mean((2, 4)) / 16), 15).astype(np.int64).reshape(-1, 196)
XT = 100000 + 400 + Lt
res = []
for s in (1, 2, 3):
    e = json.load(open(f'fpga_runs/m14s{s}/expected.json')); mn_rtl.SEED = s; net = mn_rtl.make_net()
    TY, TN = [], []
    for k in range(10):
        T = out_times(net, np.array(e['classes'][str(k)]['final']), XT); TY.append(T[:, 0::2]); TN.append(T[:, 1::2])
    TY = np.stack(TY, 1); TN = np.stack(TN, 1); S = (TN - TY).sum(2)
    ms = float((S.argmax(1) == yt).mean()); srt = np.sort(S, 1); msm = float(((S.argmax(1) == yt) & (srt[:, -1] - srt[:, -2] >= 2)).mean())
    score = (TY < TN).sum(2); cand = score == score.max(1, keepdims=True)
    pl = float((np.where(cand, np.arange(10)[None, :], 99).argmin(1) == yt).mean())
    pm = float((np.where(cand, S, -(1 << 30)).argmax(1) == yt).mean())
    res.append(dict(seed=s, margin_sum=round(ms, 4), margin_sum_lead2=round(msm, 4), pair_vote_tie_low=round(pl, 4), pair_vote_tie_margin=round(pm, 4)))
out['mnist_test'] = dict(n=len(yt), per_seed=res, mean={k: round(float(np.mean([r[k] for r in res])), 4) for k in res[0] if k != 'seed'})
print(json.dumps(out, indent=1)); json.dump(out, open('v3/test_d14.json', 'w'), indent=1)
