"""Validate the S4NN port on MNIST with the reference code's own hyperparameters (784-400-10, tmax 256)."""
import numpy as np, time, sys, mirsa2 as m
from numba.typed import List
def idx(p, off): return np.frombuffer(open(p, 'rb').read(), np.uint8)[off:]
import os; D = os.environ.get('MNIST_DIR', './data/mnist/')   # official MNIST (12-06: earlier runs used a local copy with 77 duplicated test images)
Xtr = idx(D + 'train-images-idx3-ubyte', 16).reshape(-1, 784); ytr = idx(D + 'train-labels-idx1-ubyte', 8).astype(np.int64)
Xte = idx(D + 't10k-images-idx3-ubyte', 16).reshape(-1, 784); yte = idx(D + 't10k-labels-idx1-ubyte', 8).astype(np.int64)
T = 256; enc = lambda X: np.floor((255 - X.astype(np.float64)) * T / 255).astype(np.int64)
tX = enc(np.vstack([Xtr, Xte])); y = np.concatenate([ytr, yte]); tr = np.arange(60000); te = np.arange(60000, 70000)
rng = np.random.default_rng(0); Ws = List(); ths = List()
Ws.append(rng.uniform(0, 5, (400, 784))); Ws.append(rng.uniform(0, 48, (10, 400))); ths.append(100.); ths.append(100.)
lrs = np.array([.2, .2]); ep = int(sys.argv[1])
for e in range(ep):
    t0 = time.time(); m.train_epoch(tX, y, rng.permutation(tr), Ws, ths, T, lrs, 3, 1e-6, False, 0, 16., 1, False, False)
    a, tie = m.evaluate(tX[te], y[te], Ws, ths, T, 1)
    print(f'epoch {e+1}: test tie_ok {a[0]:.4f}  tie_v {a[1]:.4f}  first {a[2]:.4f}  ties {tie:.3f}  ({time.time()-t0:.0f}s)', flush=True)
