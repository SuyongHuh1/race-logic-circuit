"""Compare the first k RTL training frames (rtl/p2_nmchk.txt) with fasthw_q15 trained one epoch on the first k images (same order, no sleep)."""
import sys, os, copy, json
os.environ['NE_T'] = '1024'
sys.argv = [sys.argv[0], 'E1', '101', '/dev/null']
sys.path.insert(0, './nm'); sys.path.insert(0, '.')
import nm_run as R, numpy as np
from fasthw_q15 import train_fast
X, y, itr, iva = R.load(); itr = itr[:260]; XB, yB = X[itr], y[itr]; net = R.make(); K = 3
lines = open('rtl/p2_nmchk.txt').read().splitlines()
D = [np.array(list(map(int, l.split()[1:]))) for l in lines if l.startswith('D') and len(l.split()) == 1033]
res = []
for k in range(1, len(D) + 1):
    f = train_fast(copy.deepcopy(net), XB[:k], np.tile((yB[:k] == K).astype(np.int64)[:, None], (1, 8)), 1, rmode=0, order=1)
    res.append((k, int((D[k - 1] == np.asarray(f['final'])).sum()), int((np.asarray(f['final']) != np.concatenate(net.dly)).sum())))
print(res)
