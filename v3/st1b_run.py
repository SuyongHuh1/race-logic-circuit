"""3-3 stage 1 worker: run one spec on the 210 dev truth tables. Spec JSON as argv[1], out jsonl argv[2]. Env constants set by caller."""
import sys, json, math, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'v2')
from multiprocessing import Pool
from golden import GoldenNet
from fasthw_cyc import train_fast, _forward
C = json.load(open('v3/cyc_coef.json'))['coef']
from v12test import tables
SP = json.loads(sys.argv[1]); KEY = sys.argv[3]
def gap_eval(net, r, X):
    ncell = net.n_cells; F = r['dly'].shape[1]; src = np.zeros((ncell, F), np.int64)
    for c in range(ncell): src[c, :len(net.src[c])] = net.src[c]
    t = np.zeros(net.n_src + ncell, np.int64); cause = np.zeros(ncell, np.int64); a = np.zeros(F, np.int64); arr = np.zeros((ncell, F), np.int64)
    X = np.asarray(X, np.int64); mins = []
    for i in range(len(X)):
        _forward(X, i, net.n_bits_in, net.n_src, ncell, src, r['fan'], np.array(net.theta, np.int64), r['dly'], np.array(net.xs, np.uint64), 0, 1,
                 t, cause, a, arr, np.zeros((ncell, F), np.int64), np.array(net.xs2, np.uint64))
        mins.append(t.copy())
    return mins
def run(it):
    d = math.ceil(math.log2(it['nin'])) + (1 if SP['depth'] == 'lo' else 2)
    w = SP['w']; net = GoldenNet(it['nin'], it['nout'], [w + (w // 2) * (it['nout'] - 1)] * d, fan_in=SP['fan'], theta_choices=tuple(SP['th']),
                                 seed=it['seed'], n_init=tuple(SP['n_init']), skip=False, disjoint_out=True)
    r = train_fast(net, it['X'], it['Y'], 6000, margin=SP['M'], rmode=1, order=1)
    T = gap_eval(net, r, it['X']); ON = net.out_nodes; g2 = 0
    for i, t in enumerate(T):
        ok = all((t[ON[2*b+1]] - t[ON[2*b]] if it['Y'][i][b] else t[ON[2*b]] - t[ON[2*b+1]]) >= 2 for b in range(it['nout']))
        g2 += ok
    cyc = r['cyc_train'] + r['cyc_eval'] + C[0] * r['frames_train'] + C[1] * r['frames_eval'] + C[2] * r['frames_train'] * d + C[3] * r['epochs']
    return dict(key=KEY, g=it['g'], f=it['f'], ok=bool(r['ok']), hits=int(r['hits']), N=int(r['N']), epochs=int(r['epochs']), cycles=float(cyc), edges=int(sum(r['fan'])), ok_m2=g2 == len(T))
if __name__ == '__main__':
    T = tables(seed=20261203, groups=((3, 1), (4, 1), (4, 2), (5, 1), (5, 2), (6, 1), (6, 2), (7, 1), (7, 2)), base=3000)
    T = sorted(T, key=lambda t: -t['nin'] * t['nout'])
    with Pool(2) as p, open(sys.argv[2], 'a') as fo:
        for r in p.imap_unordered(run, T, chunksize=1):
            fo.write(json.dumps(r) + '\n'); fo.flush()
