"""K3-b: same-budget MLP curve on MNIST (val only)."""
import sys, json, numpy as np, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '.')
import mnist_size as M
from sklearn.neural_network import MLPClassifier
X, y = M.load(); L = ((X - 100000) % 100).astype(float)
r = np.random.default_rng(7); perm = r.permutation(50000); tr = np.sort(perm[:4096]); va = np.arange(50000, 60000)
mu, sd = L[tr].mean(0), L[tr].std(0) + 1e-6; Z = (L - mu) / sd
grid = [(lr, a, it) for lr in (1e-3, 3e-3) for a in (1e-4, 1e-3, 1e-2) for it in (100, 300)]
for h in map(int, sys.argv[1:]):
    best = max((np.mean([MLPClassifier((h,), learning_rate_init=lr, alpha=a, max_iter=it, random_state=s).fit(Z[tr], y[tr]).score(Z[va], y[va]) for s in (100, 101, 102)]), (lr, a, it)) for lr, a, it in grid)
    rec = dict(h=h, params=207 * h + 10, val=best[0], hp=best[1]); print(rec, flush=True)
    open('./v3/k3_mlp.jsonl', 'a').write(json.dumps(rec) + '\n')
