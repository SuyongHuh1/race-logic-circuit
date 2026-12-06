"""Scaling diagnosis on a NEW dev set (gen seed 777, net seeds 2000+f). Test set untouched."""
import numpy as np, json, math
from multiprocessing import Pool
from golden import GoldenNet
from fasthw import train_fast
from p25 import bits

def tables():
    rng = np.random.default_rng(777); T = []
    for nin, nout in ((3, 2), (4, 1), (5, 1)):
        for f in range(30):
            X = [bits(v, nin) for v in range(2 ** nin)]; cols = []
            for _ in range(nout):
                while True:
                    c = rng.integers(0, 2, 2 ** nin)
                    if 0 < c.sum() < 2 ** nin: break
                cols.append(c)
            T.append(dict(g=f'{nin}x{nout}', nin=nin, nout=nout, f=f, X=X,
                          Y=[[int(cols[o][v]) for o in range(nout)] for v in range(2 ** nin)], seed=2000 + f))
    return T

def depth(nin): return 2 * math.ceil(math.log2(nin))
V = {  # name: (width_mult, depth_override, fan, train kwargs, epochs)
 'base':      (1, None, 6, {}, 1500),
 'ep6000':    (1, None, 6, {}, 6000),
 'w64':       (2, None, 6, {}, 1500),
 'w128':      (4, None, 6, {}, 1500),
 'd2':        (1, 2, 6, {}, 1500),
 'd8':        (1, 8, 6, {}, 1500),
 'fan6_hash': (1, None, 6, dict(rmode=2), 1500),
 'fan8_hash': (1, None, 8, dict(rmode=2), 1500),
 'fan12_hash':(1, None, 12, dict(rmode=2), 1500),
 'kc2':       (1, None, 6, dict(kmode=3, kconst=2), 1500),
 'kc3':       (1, None, 6, dict(kmode=3, kconst=3), 1500),
 'kc4':       (1, None, 6, dict(kmode=3, kconst=4), 1500),
}

def run(args):
    v, it = args
    wm, dov, fan, kw, ep = V[v]
    w = (32 + 16 * (it['nout'] - 1)) * wm
    L = [w] * (dov or depth(it['nin']))
    net = GoldenNet(it['nin'], it['nout'], L, fan_in=fan, seed=it['seed'])
    r = train_fast(net, it['X'], it['Y'], ep, **kw)
    out = dict(v=v, g=it['g'], f=it['f'], ok=r['ok'], hits=r['hits'], N=r['N'], epochs=r['epochs'])
    if v == 'base':
        nsrc = net.n_src
        lay = []
        for nodes in net.layer_nodes:
            cs = [n - nsrc for n in nodes]
            lay.append([float(np.mean(r['upd'][cs] > 0)), float(np.mean(r['upd'][cs]))])
        h = r['hist'].tolist()
        best = max(h); last_imp = next(i for i, x in enumerate(h) if x == best) * 5
        tail = h[-50:]
        allv = np.concatenate([r['dly'][c, :r['fan'][c]] for c in range(len(r['fan']))])
        out.update(layers=lay, best=best, last_improve_ep=last_imp, tail_distinct=len(set(tail)),
                   tail_mean=float(np.mean(tail)), clip=r['clip'].tolist(), tok_frames=r['tok_frames'],
                   at_lo=float(np.mean(allv == 2)), at_hi=float(np.mean(allv == 200)))
    return out

if __name__ == '__main__':
    T = tables()
    jobs = [(v, it) for v in V for it in T]
    with Pool(2) as p:
        R = list(p.imap_unordered(run, jobs, chunksize=4))
    json.dump(R, open('diag25.json', 'w'))
    print('done', len(R))
