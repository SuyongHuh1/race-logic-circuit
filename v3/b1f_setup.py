"""B1-F (v3.0 physical fault recovery): fault sets on the php1 net (parity3 [12,12,12], net seed 0) + phys_ref simulation of the board protocol.
S learn (no fault) -> A frozen eval with fault -> B continue learning with fault from S (cap 3000 ep) -> C learn from the initial delays with fault."""
import sys, os, json, numpy as np; sys.path.insert(0, '.')
for k, v in dict(PHYS_V3='1', PHYS_L='12,12,12', PHYS_V15='1', PHYS_SLEEP='1', PHYS_KS='4', PHYS_SLEND='50', PHYS_KM='6', PHYS_KE='1').items(): os.environ[k] = v
import phys_ref as P
from gen_phys import build
net, X, Y = build('parity3', 0, 0, 0); nc = net.n_cells; nsrc = net.n_src
fan = [len(s) for s in net.src]; E = sum(fan)
outc = set(int(o) - nsrc for o in net.out_nodes); hid = [c for c in range(nc) if c not in outc]
rs = np.random.default_rng(20261204)
dead = sorted(int(c) for c in rs.choice(hid, round(0.1 * len(hid)), replace=False))
perm = rs.permutation(E); s2 = sorted(int(k) for k in perm[:round(0.2 * E)]); s1 = sorted(int(k) for k in perm[:round(0.1 * E)])
tap = {int(k): int(rs.integers(0, 64)) for k in s2}
F = dict(dead=dead, s1=s1, s2=s2, tap=tap)
json.dump(F, open('v3/b1f_fset.json', 'w'))
print('hidden', len(hid), 'dead', dead, 'E', E, 's1', len(s1), 's2', len(s2))
if len(sys.argv) > 1 and sys.argv[1] == 'sim':
    m = json.load(open('fpga_runs/php1/meta.json')); out = []
    for fs, kind in ((1, 'dead10'), (2, 'stuck10'), (3, 'stuck20')):
        dd = dead if fs == 1 else []; st = [] if fs == 1 else (s1 if fs == 2 else s2)
        for i in range(10):
            sd = 0 if i == 0 else (i * 0x9E3779B9) & 0xffffffff
            S = P.run('parity3', 0, 0, 0, 3000, m, sd)
            dA = list(S['d']); dC = list(m['d0'])
            for k in st: dA[k] = tap[k]; dC[k] = tap[k]
            A = P.eval_acc('parity3', 0, 0, 0, m, dA, dead=dd)
            B = P.run('parity3', 0, 0, 0, 3000, m, sd, d_init=dA, dead=dd, stuck=st)
            C = P.run('parity3', 0, 0, 0, 3000, m, sd, d_init=dC, dead=dd, stuck=st)
            out.append(dict(kind=kind, seed=i, S_ep=S['ep'], S_hits=S['hits'], A=A, B_ep=B['ep'], B_hits=B['hits'], C_ep=C['ep'], C_hits=C['hits']))
            print(json.dumps(out[-1]), flush=True)
    json.dump(out, open('v3/b1f_sim.json', 'w'))
    for kind in ('dead10', 'stuck10', 'stuck20'):
        o = [r for r in out if r['kind'] == kind]
        print(kind, 'A mean', np.mean([r['A'] for r in o]), 'B solved', sum(r['B_hits'] == 8 for r in o), 'B ep med', np.median([r['B_ep'] for r in o]), 'C solved', sum(r['C_hits'] == 8 for r in o), 'C ep med', np.median([r['C_ep'] for r in o]))
