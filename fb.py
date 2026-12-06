"""Theory feedback check on dev set 777 (layered, 1500 epochs to keep differences visible)."""
import numpy as np, json, math
from multiprocessing import Pool
from collections import defaultdict
from golden import GoldenNet
from fasthw import train_fast
from noskip import tables
def layers(it, last=None):
    W = 32 + 16 * (it['nout'] - 1); D = 2 * math.ceil(math.log2(it['nin']))
    L = [W] * D
    if last == 'nF': L[-1] = 2 * it['nout'] * 6
    return L
V = {  # name: (last, net kwargs, train kwargs)
 'v12':          (None, {}, {}),
 'v12_rm2':      (None, {}, dict(rmode=2)),
 'last=n_o*F':   ('nF', {}, {}),
 'outfan=W':     (None, 'ofiW', dict(rmode=2)),
 'init35-45':    (None, dict(n_init=(35, 45)), {}),
 'init40':       (None, dict(n_init=(40, 40)), {}),
 'init35-45+last': ('nF', dict(n_init=(35, 45)), {}),
}
def run(args):
    v, it = args; last, nk, tk = V[v]
    L = layers(it, last)
    kw = dict(skip=False)
    if nk == 'ofiW': kw['out_fan_in'] = L[-1]
    elif nk: kw.update(nk)
    net = GoldenNet(it['nin'], it['nout'], L, seed=it['seed'], **kw)
    r = train_fast(net, it['X'], it['Y'], 1500, **tk)
    hid = [n - net.n_src for nodes in net.layer_nodes[:-1] for n in nodes]
    return dict(v=v, g=it['g'], ok=r['ok'], hits=r['hits'], N=r['N'], cov=float(np.mean(r['upd'][hid] > 0)), cells=net.n_cells)
if __name__ == '__main__':
    T = tables()
    with Pool(2) as p:
        R = list(p.imap_unordered(run, [(v, it) for v in V for it in T], chunksize=4))
    json.dump(R, open('fb.json', 'w'))
    by = defaultdict(list)
    for r in R: by[(r['v'], r['g'])].append(r)
    G = ('3x2', '4x1', '4x2', '5x1', '5x2')
    print(' ' * 16 + ''.join(f'{g:>8s}' for g in G) + '   total  hidden-learning  cells(5x1)')
    for v in V:
        ks = [sum(r['ok'] for r in by[(v, g)]) for g in G]
        cov = np.mean([r['cov'] for g in G for r in by[(v, g)]])
        print(f'{v:16s}' + ''.join(f'{k:8d}' for k in ks) + f'   {sum(ks):3d}/150   {cov:.0%}   {by[(v,"5x1")][0]["cells"]}', flush=True)
