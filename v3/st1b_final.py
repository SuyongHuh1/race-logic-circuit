import json, sys, numpy as np
sys.argv=['x']; exec(open('v3/st1b_driver.py').read().split("cur = dict(BASE)")[0])
v14 = dict(w=24, depth='lo', fan=6, th=[2, 3], n_init=[20, 60], M=6, EVM=2, SIG0=8.0, SIG1=0.5, SHAPE='geo', TLATE=40, GMAX=3, NMAX=127)
fin = json.load(open('v3/spec_st1b.json')); A = ensure(fin); B = ensure(v14); c = compare(A, B); print(json.dumps(c))
for g in ['3x1','4x1','4x2','5x1','5x2','6x1','6x2','7x1','7x2']:
    a=[A[k] for k in A if k[0]==g]; b=[B[k] for k in B if k[0]==g]
    print(g, 'succ', sum(r['ok'] for r in a), sum(r['ok'] for r in b), 'med ep', np.median([r['epochs'] for r in a]), np.median([r['epochs'] for r in b]),
          'med Mcyc %.3f %.3f' % (np.median([r['cycles'] for r in a])/1e6, np.median([r['cycles'] for r in b])/1e6), 'edges', np.mean([r['edges'] for r in a]), np.mean([r['edges'] for r in b]))
