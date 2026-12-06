"""Z2 N-MNIST with v3.0 MNIST final (mV3p_nR). Usage: python nm/nm_run.py <enc E1|E2|E3> <seed> <out.jsonl> [test]"""
import sys, os, json, copy
VER = os.environ.get('NM_VER', 'v3')   # V9 (12-06): NM_VER=v15 runs the v1.5 MNIST final configuration mX_v15_R
if VER == 'v15':
    os.environ.update(dict(SIG0='8', SIG1='0.5', GMAX='3', THETA='3', NMAX='127', NMIN='2', EVM='2', KSUB='0', KCAP='99', ACCW='0', ROT='1'))
else:
    os.environ.update(dict(SIG0='8', SIG1='0.5', GMAX='3', THETA='3', NMAX='127', NMIN='2', EVM='2', KSUB='0', KCAP='99', ACCW='0',
                           TOKMODE='4', TOKK='1', TOKMIN='1', TSTALL='0', ROT='0', SLEEP='3', KS='5', SLEND='50'))
sys.path.insert(0, '.')
import numpy as np
from multiprocessing import Pool
from golden import GoldenNet
from fasthw_q15 import train_fast
from race_judge import out_times
ENC, SEED, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]; TEST = len(sys.argv) > 4 and sys.argv[4] == 'test'
L, FAN, OFAN, OTH, RF, E = [80, 60], 6, 12, 3, 5, 500
def ticks(T, span_us):
    t = T.astype(np.int64) * 8; tk = np.minimum(60, t * 60 // span_us); return np.where(T >= 65535, 255, tk)
def encode(d):
    if ENC == 'E2':
        T = ticks(d['F3'], 105000).reshape(-1, 3, 289, 2)          # seg, pixel, pol
        return (300000 + T[..., 0] * 256 + T[..., 1]).reshape(len(T), -1)
    if ENC == 'E4':                                   # complementary rail per (pixel, pol) channel
        T = ticks(d['F'], 315000)                      # (N, 578)
        B = np.where(T == 255, 0, 60 - T)
        return 300000 + T * 256 + B
    T = ticks(d['F'], 315000).reshape(-1, 289, 2)
    if ENC == 'E3':
        C = d['C'].reshape(-1, 289, 2).astype(np.int64)
        for i in range(len(C)):
            nz = C[i][C[i] > 0]; thr = np.median(nz) if len(nz) else 0
            T[i][C[i] < thr] = 255
    return 300000 + T[..., 0] * 256 + T[..., 1]
_CACHE = {}
def load():
    if 'd' in _CACHE: return _CACHE['d']
    tr = np.load('./nm/nm_train.npz'); idx = tr['id'] - 1
    assert (idx == np.arange(60000)).all()
    r = np.random.default_rng(7); perm = r.permutation(50000); itr = np.sort(perm[:4096]); iva = np.arange(50000, 60000)
    keep = np.concatenate([itr, iva]); sub = {k: tr[k][keep] for k in ('F', 'F3', 'C')}
    X = encode(sub); y = tr['y'].astype(np.int64)[keep]
    _CACHE['d'] = (X, y, np.arange(len(itr)), np.arange(len(itr), len(keep))); return _CACHE['d']
def make():
    nbits = 578 if ENC == 'E4' else 289 * (3 if ENC == 'E2' else 1)
    net = GoldenNet(nbits, 8, L, fan_in=FAN, seed=SEED, skip=False, disjoint_out='all', out_fan_in=OFAN, out_theta=OTH)
    rr = np.random.default_rng(SEED + 5); segs = 3 if ENC == 'E2' else 1
    for nd in net.layer_nodes[0]:
        c = nd - net.n_src; cy, cx = rr.integers(0, 17 - RF + 1, size=2)
        if ENC == 'E4':
            rails = [2 * (2 * ((cy + i) * 17 + cx + j) + p) + b for i in range(RF) for j in range(RF) for p in (0, 1) for b in (0, 1)]
        else:
            rails = [2 * (s * 289 + (cy + i) * 17 + cx + j) + b for s in range(segs) for i in range(RF) for j in range(RF) for b in (0, 1)]
        net.src[c] = np.array(sorted(rr.choice(rails, size=len(net.src[c]), replace=False))).astype(int)
    return net
def one(k):
    X, y, itr, iva = load(); net = make()
    f = train_fast(copy.deepcopy(net), X[itr], np.tile((y[itr] == k).astype(np.int64)[:, None], (1, 8)), E, rmode=0, order=1)
    return k, np.array(f['final']), f['epochs'], f.get('sleep_frames', 0)
def judge(Tl, yv):
    TY = np.stack([T[:, 0::2] for T in Tl], 1); TN = np.stack([T[:, 1::2] for T in Tl], 1)
    S = (TN - TY).sum(2); score = (TY < TN).sum(2); cand = score == score.max(1, keepdims=True)
    return dict(tie_low=float((np.where(cand, np.arange(10)[None, :], 99).argmin(1) == yv).mean()),
                margin_sum=float((S.argmax(1) == yv).mean()))
if __name__ == '__main__':
    X, y, itr, iva = load(); net = make()   # loaded before fork; workers reuse cache
    fn = f'./nm/fin_{ENC}_{SEED}.npz' if VER == 'v3' else f'./nm/fin_{VER}_{ENC}_{SEED}.npz'
    if os.path.exists(fn):
        Z = np.load(fn); R = [(k, Z[f'c{k}'], 0, 0) for k in range(10)]
    else:
        with Pool(2) as p: R = sorted(p.map(one, range(10)), key=lambda q: q[0])
        np.savez(fn, **{f'c{k}': q[1] for k, q in enumerate(R)})
    res = dict(ver=VER, enc=ENC, seed=SEED, split='val+test' if TEST else 'val', edges=int(sum(len(q[1]) for q in R)), epochs=float(np.mean([q[2] for q in R])), sframes=float(np.mean([q[3] for q in R])))
    res.update(judge([out_times(net, q[1], X[iva]) for q in R], y[iva]))
    if TEST:
        te = np.load('./nm/nm_test.npz'); Xt = encode(te); yt = te['y'].astype(np.int64)
        r2 = judge([out_times(net, q[1], Xt) for q in R], yt); res.update({'test_' + k: v for k, v in r2.items()})
    open(OUT, 'a').write(json.dumps(res) + '\n'); print(res)
