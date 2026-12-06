"""Follow-up: do the two rails of an output bit sharing parents cause token cancellation?"""
import numpy as np, json, math
from multiprocessing import Pool
from collections import defaultdict
from golden import GoldenNet
from fasthw import train_fast
from noskip import tables
def rewire(net, mode, seed):
    rng = np.random.default_rng(seed + 55)
    nsrc = net.n_src; prev = list(net.layer_nodes[-2])
    for b in range(net.n_bits_out):
        c1, c0 = net.out_nodes[2*b] - nsrc, net.out_nodes[2*b+1] - nsrc
        s1 = list(net.src[c1])
        if mode == 'disjoint':
            pool = [p for p in prev if p not in s1]
            net.src[c0] = np.array(rng.choice(pool, size=len(net.src[c0]), replace=False))
        elif mode == 'same':
            net.src[c0] = np.array(s1)
    return net
def overlap(net):
    nsrc = net.n_src; o = []
    for b in range(net.n_bits_out):
        a = set(net.src[net.out_nodes[2*b]-nsrc]); c = set(net.src[net.out_nodes[2*b+1]-nsrc]); o.append(len(a & c))
    return o
def run(args):
    v, it = args
    L = [32 + 16 * (it['nout'] - 1)] * (2 * math.ceil(math.log2(it['nin'])))
    if v.startswith('last12'): L[-1] = 2 * it['nout'] * 6
    net = GoldenNet(it['nin'], it['nout'], L, seed=it['seed'], skip=False)
    ov0 = overlap(net)
    if v.endswith('disjoint'): rewire(net, 'disjoint', it['seed'])
    if v.endswith('same'): rewire(net, 'same', it['seed'])
    r = train_fast(net, it['X'], it['Y'], 1500)
    return dict(v=v, g=it['g'], ok=r['ok'], ov=sum(ov0) / len(ov0))
if __name__ == '__main__':
    T = tables()
    V = ['v12', 'v12_disjoint', 'v12_same', 'last12', 'last12_disjoint']
    with Pool(2) as p:
        R = list(p.imap_unordered(run, [(v, it) for v in V for it in T], chunksize=4))
    by = defaultdict(list)
    for r in R: by[(r['v'], r['g'])].append(r)
    G = ('3x2', '4x1', '4x2', '5x1', '5x2')
    print(' ' * 17 + ''.join(f'{g:>7s}' for g in G) + '  total   mean shared parents (before rewire)')
    for v in V:
        ks = [sum(r['ok'] for r in by[(v, g)]) for g in G]
        print(f'{v:17s}' + ''.join(f'{k:7d}' for k in ks) + f'  {sum(ks):3d}/150   {np.mean([r["ov"] for g in G for r in by[(v,g)]]):.2f}', flush=True)
    # per-net: does natural overlap predict failure under v12?
    base = [r for r in R if r['v'] == 'v12']
    for o in sorted(set(round(r['ov']) for r in base)):
        S = [r for r in base if round(r['ov']) == o]
        print(f'v12 nets with ~{o} shared parents: {sum(r["ok"] for r in S)}/{len(S)} solved')
    json.dump(R, open('fb2.json', 'w'))
