"""S1 combination check: run one cumulative spec (json) on dev set 20261203 incl. 6-input groups. env SIG1/GMAX/NMAX set by caller."""
import sys, json, math
sys.path.insert(0, '.'); sys.path.insert(0, 'v2')
from multiprocessing import Pool
from golden import GoldenNet
from fasthw import train_fast
from v12test import tables
def run(a):
    name, sp, it, E = a
    w = sp['w']; depth = 2 * math.ceil(math.log2(it['nin'])) if sp['depth'] == 'std' else math.ceil(math.log2(it['nin'])) + 1
    net = GoldenNet(it['nin'], it['nout'], [w + (w // 2) * (it['nout'] - 1)] * depth, fan_in=sp['fan'], theta_choices=tuple(sp['th']),
                    seed=it['seed'], n_init=tuple(sp['n_init']), skip=False, disjoint_out=True)
    r = train_fast(net, it['X'], it['Y'], E, margin=sp['M'], rmode=sp['rmode'], order=sp['order'])
    return dict(c=name, g=it['g'], f=it['f'], E=E, ok=bool(r['ok']), hits=int(r['hits']), N=int(r['N']), epochs=int(r['epochs']), edges=int(sum(r['fan'])))
if __name__ == '__main__':
    name, sp, E, outp = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    T = tables(seed=20261203, groups=((3, 1), (4, 1), (4, 2), (5, 1), (5, 2), (6, 1), (6, 2)), base=3000)
    jobs = sorted([(name, sp, it, E) for it in T], key=lambda j: -j[2]['nin'] * j[2]['nout'])
    with Pool(2) as p, open(outp, 'a') as fo:
        for r in p.imap_unordered(run, jobs, chunksize=1):
            fo.write(json.dumps(r) + '\n'); fo.flush()
