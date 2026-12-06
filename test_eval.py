"""ONE-TIME test-set evaluation with board-verified delays (board == golden, bit-exact).
digits: 500 held-out test images, 5 seeds (d1s1b..d1s5b). MNIST: official 10k test set, 14x14 graded, mn1b (10 class boards)."""
import json, numpy as np, dgray as d, mn_rtl, mnist_size as M
from golden import GoldenNet
from digits import predict
from race_judge import out_times
out = {}
# digits
Xg = d.Xg(4); acc = []
for s in range(1, 6):
    e = json.load(open(f'fpga_runs/d1s{s}b/expected.json'))
    net = GoldenNet(64, 10, [96, 60], seed=s, skip=False, disjoint_out='all', out_fan_in=12, out_theta=4)
    p, _ = predict(net, np.array(e['final']), Xg[d.te]); acc.append(float((p == d.y[d.te]).mean()))
out['digits_test'] = dict(n=len(d.te), per_seed=[round(a, 4) for a in acc], mean=round(float(np.mean(acc)), 4), std=round(float(np.std(acc)), 4))
# MNIST official test set
def idx(p, off): return np.frombuffer(open(p, 'rb').read(), np.uint8)[off:]
Xt = idx('/tmp/mnist_x/t10k-images-idx3-ubyte', 16).reshape(-1, 28, 28).astype(np.int64)
yt = idx('/tmp/mnist_x/t10k-labels-idx1-ubyte', 8).astype(np.int64)
Lt = np.minimum(np.floor(Xt.reshape(-1, 14, 2, 14, 2).mean((2, 4)) / 16), 15).astype(np.int64).reshape(-1, 196)
XT = 100000 + 400 + Lt
e = json.load(open('fpga_runs/mn1b/expected.json')); net = mn_rtl.make_net()
TY, TN = [], []
for k in range(10):
    T = out_times(net, np.array(e['classes'][str(k)]['final']), XT); TY.append(T[:, 0::2]); TN.append(T[:, 1::2])
TY = np.stack(TY, 1); TN = np.stack(TN, 1)
ms = float(((TN - TY).sum(2).argmax(1) == yt).mean())
score = (TY < TN).sum(2); cand = score == score.max(1, keepdims=True)
pv = float((np.where(cand, np.arange(10)[None, :], 99).argmin(1) == yt).mean())
out['mnist_test'] = dict(n=len(yt), margin_sum=round(ms, 4), pair_vote_tie_low=round(pv, 4))
print(json.dumps(out, indent=1)); json.dump(out, open('test_results.json', 'w'), indent=1)
