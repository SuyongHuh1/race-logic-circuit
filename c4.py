"""C4: does using slices of one xorshift32 per cell hurt vs independent randomness?
Also checks sequential pattern order (hardware-simple) vs shuffled."""
import numpy as np, sys, json
from golden import GoldenNet, train_golden
from racesim import task
rand, order, name = sys.argv[1], sys.argv[2], sys.argv[3]
layers=[int(v) for v in sys.argv[4].split(',')]; th=tuple(int(v) for v in sys.argv[5].split(','))
seeds=[int(s) for s in sys.argv[6].split(',')]; E=int(sys.argv[7])
X,Y=task(name); out=[]
for s in seeds:
    net=GoldenNet(len(X[0]),len(Y[0]),layers,fan_in=6,theta_choices=th,seed=s,rand=rand)
    out.append(train_golden(net,X,Y,epochs=E,order=order,seed=s)['acc'])
print(json.dumps(dict(rand=rand,order=order,task=name,success=float(np.mean([a==1.0 for a in out])),mean=float(np.mean(out)),runs=out)),flush=True)
