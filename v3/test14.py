"""v1.4 final spec, one-time test on NEW test set (seed 20261204, 3x1..6x2 x30). Pre-registered 2026-12-02."""
import sys, json, math
sys.path.insert(0, '.'); sys.path.insert(0, 'v2')
from multiprocessing import Pool
from golden import GoldenNet
from fasthw import train_fast
from v12test import tables
SP = json.load(open('v3/spec_v14.json'))
def run(a):
    it, E = a
    depth = 2 * math.ceil(math.log2(it['nin'])) if SP['depth'] == 'std' else math.ceil(math.log2(it['nin'])) + 1
    w = SP['w']; net = GoldenNet(it['nin'], it['nout'], [w + (w // 2) * (it['nout'] - 1)] * depth, fan_in=SP['fan'], theta_choices=tuple(SP['th']),
                    seed=it['seed'], n_init=tuple(SP['n_init']), skip=False, disjoint_out=True)
    r = train_fast(net, it['X'], it['Y'], E, margin=SP['M'], rmode=SP['rmode'], order=SP['order'])
    return dict(g=it['g'], f=it['f'], E=E, ok=bool(r['ok']), hits=int(r['hits']), N=int(r['N']), epochs=int(r['epochs']), edges=int(sum(r['fan'])))
if __name__ == '__main__':
    E = int(sys.argv[1]); out = sys.argv[2]
    T = tables(seed=20261204, groups=((3,1),(3,2),(4,1),(4,2),(5,1),(5,2),(6,1),(6,2)), base=5000)
    with Pool(2) as p, open(out, 'a') as fo:
        for r in p.imap_unordered(run, [(it, E) for it in T], chunksize=1):
            fo.write(json.dumps(r) + '\n'); fo.flush()
