"""V10-A5 (pre-registered 2026-12-06 19:15 KST): N-MNIST on the board. v3.0 mV3p_nR, E1 code, OvR 10 classes, 500 epochs,
first 1,024 of the 4,096 training images (board M10K limit). Usage: python3 nm/nm_board.py sim <seed> <NE_T> <out.npz>
NE_T = 0: no-event rails never fire (simulator as in the paper); NE_T = 1024: they fire at 1,024 ticks (board encoding)."""
import sys, os
mode, SEED, NE = sys.argv[1], int(sys.argv[2]), sys.argv[3]; OUT = sys.argv[4] if len(sys.argv) > 4 else None
os.environ['NE_T'] = NE
sys.argv = [sys.argv[0], 'E1', str(SEED), '/dev/null']
sys.path.insert(0, './nm'); sys.path.insert(0, '.'); sys.path.insert(0, './tools')
import nm_run as R   # sets the v3.0 env before importing fasthw_q15
import copy, numpy as np
from multiprocessing import Pool
from fasthw_q15 import train_fast
NB, E = 1024, 500
X, y, itr, iva = R.load(); itr = itr[:NB]; XB, yB = X[itr], y[itr]
net = R.make()
def one(k):
    f = train_fast(copy.deepcopy(net), XB, np.tile((yB == k).astype(np.int64)[:, None], (1, 8)), E, rmode=0, order=1)
    return k, dict(stop_ep=int(f['epochs'] - 1), hits=int(f['hits']), final=np.array(f['final']), sleep_frames=int(f.get('sleep_frames', 0)))
if __name__ == '__main__' and mode == 'sim':
    with Pool(2) as p: res = dict(p.map(one, range(10)))
    out = OUT
    np.savez(out, **{f'c{k}': res[k]['final'] for k in range(10)}, stop=np.array([res[k]['stop_ep'] for k in range(10)]),
             hits=np.array([res[k]['hits'] for k in range(10)]), sf=np.array([res[k]['sleep_frames'] for k in range(10)]))
    import prov; prov.write(out)
    print('seed', SEED, 'NE_T', NE, 'hits', [res[k]['hits'] for k in range(10)], 'sf', [res[k]['sleep_frames'] for k in range(10)])
