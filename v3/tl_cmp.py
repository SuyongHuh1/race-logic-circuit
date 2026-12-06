"""T_LATE 40 vs 80 on v1.5 candidate: success, epochs, and exact board clock cycles (cycle model calibrated on 8 boards, error 0%).
Dev set 20261203 groups 3x1..6x2 (210) + 7x1, 7x2 (60, generated after the others from the same seed). Usage: TLATE=.. python v3/tl_cmp.py out"""
import sys, json, math, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'v2')
from multiprocessing import Pool
from golden import GoldenNet, T_LATE
from fasthw_cyc import train_fast
from v12test import tables
C = json.load(open('v3/cyc_coef.json'))['coef']
def run(it):
    d = math.ceil(math.log2(it['nin'])) + 1
    net = GoldenNet(it['nin'], it['nout'], [24 + 12 * (it['nout'] - 1)] * d, fan_in=5, theta_choices=(3,), seed=it['seed'], skip=False, disjoint_out=True)
    r = train_fast(net, it['X'], it['Y'], 6000, margin=6, rmode=1, order=1)
    cyc = r['cyc_train'] + r['cyc_eval'] + C[0] * r['frames_train'] + C[1] * r['frames_eval'] + C[2] * r['frames_train'] * d + C[3] * r['epochs']
    return dict(T=T_LATE, g=it['g'], f=it['f'], ok=bool(r['ok']), epochs=int(r['epochs']), cycles=float(cyc), cyc_per_frame=float(r['cyc_train'] / max(1, r['frames_train'])))
if __name__ == '__main__':
    T = tables(seed=20261203, groups=((3, 1), (4, 1), (4, 2), (5, 1), (5, 2), (6, 1), (6, 2), (7, 1), (7, 2)), base=3000)
    T = sorted(T, key=lambda t: -t['nin'] * t['nout'])
    with Pool(2) as p, open(sys.argv[1], 'a') as fo:
        for r in p.imap_unordered(run, T, chunksize=1): fo.write(json.dumps(r) + '\n'); fo.flush()
