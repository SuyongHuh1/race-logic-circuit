"""v3 S1: re-tune spec parameters on proposed structure (v1.3: no skip, disjoint rail parents) + v2 stop (EVM=2).
One-at-a-time sweep around current values. Dev set seed 20261203 (3x1,4x1,4x2,5x1,5x2 x30), no test set.
Usage: [SIG0=.. SIG1=.. NMAX=.. GMAX=..] EVM=2 python v3/s1.py <cond> <E> <out>"""
import sys, os, json, math
sys.path.insert(0, '.'); sys.path.insert(0, 'v2')
from multiprocessing import Pool
from golden import GoldenNet
from fasthw import train_fast
from v12test import tables
C = {'base': {}, 'M2': dict(margin=2), 'M3': dict(margin=3), 'M4': dict(margin=4), 'M9': dict(margin=9), 'M12': dict(margin=12),
     'init_10_90': dict(n_init=(10, 90)), 'init_35_45': dict(n_init=(35, 45)),
     'th12': dict(th=(1, 2)), 'th23': dict(th=(2, 3)), 'th1234': dict(th=(1, 2, 3, 4)),
     'fan4': dict(fan=4), 'fan8': dict(fan=8), 'w24': dict(w=24), 'w48': dict(w=48), 'depth_lo': dict(depth='lo'),
     'rmode1': dict(rmode=1), 'order1': dict(order=1),
     'sig0_4': {}, 'sig0_16': {}, 'sig1_05': {}, 'sig1_2': {}, 'gmax3': {}, 'gmax15': {}, 'nmax127': {}, 'nmax255': {}}
def run(a):
    cond, it, E = a; o = C[cond]
    w = o.get('w', 32); depth = (math.ceil(math.log2(it['nin'])) + 1) if o.get('depth') == 'lo' else 2 * math.ceil(math.log2(it['nin']))
    L = [w + (w // 2) * (it['nout'] - 1)] * depth
    net = GoldenNet(it['nin'], it['nout'], L, fan_in=o.get('fan', 6), theta_choices=o.get('th', (1, 2, 3)), seed=it['seed'],
                    n_init=o.get('n_init', (20, 60)), skip=False, disjoint_out=True)
    kw = {k: o[k] for k in ('margin', 'rmode', 'order') if k in o}
    r = train_fast(net, it['X'], it['Y'], E, **kw)
    out = dict(c=cond, g=it['g'], f=it['f'], E=E, ok=bool(r['ok']), hits=int(r['hits']), N=int(r['N']), epochs=int(r['epochs']),
               edges=int(sum(r['fan'])))
    if cond in ('base', 'nmax127', 'nmax255'):
        d = [int(r['dly'][c, j]) for c in range(len(r['fan'])) for j in range(r['fan'][c])]
        out.update(dmax=max(d), d99=sorted(d)[int(0.99 * (len(d) - 1))], dlo=sum(x <= 2 for x in d), dhi=sum(x >= int(os.environ.get('NMAX', 200)) for x in d), nd=len(d))
    return out
if __name__ == '__main__':
    cond, E, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    T = tables(seed=20261203, groups=((3, 1), (4, 1), (4, 2), (5, 1), (5, 2)), base=3000)
    jobs = sorted([(cond, it, E) for it in T], key=lambda j: -j[1]['nin'] * j[1]['nout'])
    with Pool(2) as p, open(outp, 'a') as fo:
        for r in p.imap_unordered(run, jobs, chunksize=1):
            fo.write(json.dumps(r) + '\n'); fo.flush()
