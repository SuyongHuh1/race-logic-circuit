"""C4 under v2: one seed per call, records margin-stop success, epochs, strict acc, margin acc."""
import numpy as np, sys, json, os
from golden import GoldenNet, train_golden
import golden
from racesim import task
rand, order, s, E = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
X,Y=task('parity3')
net=GoldenNet(len(X[0]),len(Y[0]),[32]*4,fan_in=6,theta_choices=(1,2,3),seed=s,rand=rand,skip=False,disjoint_out=True)
r=train_golden(net,X,Y,epochs=E,order=order,seed=s)
evm=golden.EVM
golden.EVM=0; strict=net.accuracy(X,Y)
golden.EVM=2; marg=net.accuracy(X,Y)
golden.EVM=evm
print(json.dumps(dict(rand=rand,order=order,seed=s,E=E,EVM=evm,stop=r['acc']==1.0,epochs=r['epochs'],strict=strict,marg=marg)),flush=True)
