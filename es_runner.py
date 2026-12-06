import numpy as np, json, argparse, time
from racesim import RaceNet, task
from control_es import loss
p=argparse.ArgumentParser(); p.add_argument('--task'); p.add_argument('--layers'); p.add_argument('--fan',type=int,default=6)
p.add_argument('--th'); p.add_argument('--seeds',type=int,default=8); p.add_argument('--iters',type=int,default=3000)
a=p.parse_args(); X,Y=task(a.task); out=[]
for seed in range(a.seeds):
    net=RaceNet(len(X[0]),len(Y[0]),[int(v) for v in a.layers.split(',')],fan_in=a.fan,p_inh=0.0,theta_choices=tuple(int(v) for v in a.th.split(',')),seed=seed)
    rng=np.random.default_rng(seed); L,acc=loss(net,X,Y); it=0
    while it<a.iters and acc<1.0:
        it+=1; saved=[d.copy() for d in net.dly]
        for c in range(net.n_cells):
            m=rng.random(len(net.dly[c]))<0.05
            net.dly[c][m]=np.clip(net.dly[c][m]+rng.normal(0,0.7,m.sum()),*net.d_lim)
        L2,acc2=loss(net,X,Y)
        if L2<=L: L,acc=L2,acc2
        else: net.dly=saved
    out.append((acc,it))
print(json.dumps(dict(vars(a),success=float(np.mean([o[0]==1.0 for o in out])),mean=float(np.mean([o[0] for o in out])),runs=out)),flush=True)
