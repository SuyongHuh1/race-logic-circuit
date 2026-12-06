"""C4 on current spec v1.3: hardware RNG/order (proposed) vs ideal controls. One run per call.
task 'parity3' or 'r5x2_<f>' (new dev truth tables, seed 20261202; NOT the v1.3 test tables)."""
import numpy as np, sys, json, math
from golden import GoldenNet, train_golden
import golden
from racesim import task
rand, order, tk, s, E = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
def bits(v,n): return [(v>>q)&1 for q in range(n)]
if tk=='parity3':
    X,Y=task('parity3')
else:
    f=int(tk.split('_')[1]); rng=np.random.default_rng(20261202+f); nin,nout=5,2
    cols=[]
    for _ in range(nout):
        while True:
            c=rng.integers(0,2,2**nin)
            if 0<c.sum()<2**nin: break
        cols.append(c)
    X=[bits(v,nin) for v in range(2**nin)]; Y=[[int(cols[o][v]) for o in range(nout)] for v in range(2**nin)]
nin,nout=len(X[0]),len(Y[0])
L=[32+16*(nout-1)]*(2*math.ceil(math.log2(nin)))
net=GoldenNet(nin,nout,L,seed=s,rand=rand,skip=False,disjoint_out=True)
r=train_golden(net,X,Y,epochs=E,order=order,seed=s)
evm=golden.EVM; golden.EVM=0; strict=net.accuracy(X,Y); golden.EVM=2; marg=net.accuracy(X,Y); golden.EVM=evm
print(json.dumps(dict(rand=rand,order=order,task=tk,seed=s,E=E,stop=r['acc']==1.0,epochs=r['epochs'],strict=strict,marg=marg)),flush=True)
