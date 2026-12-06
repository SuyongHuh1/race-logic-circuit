import numpy as np, time, sys, json, argparse
from racesim import RaceNet, task, train
p=argparse.ArgumentParser()
p.add_argument('--task'); p.add_argument('--layers',default='32,32'); p.add_argument('--fan',type=int,default=6)
p.add_argument('--th',default='1,2,3'); p.add_argument('--tau',type=float,default=0.6); p.add_argument('--jit',type=float,default=0.2)
p.add_argument('--eta',type=float,default=0.05); p.add_argument('--ep',type=int,default=400); p.add_argument('--seeds',type=int,default=10)
p.add_argument('--margin',type=float,default=0.3); p.add_argument('--tag',default=''); p.add_argument('--jend',type=float,default=None)
a=p.parse_args()
X,Y=task(a.task); out=[]
for seed in range(a.seeds):
    net=RaceNet(len(X[0]),len(Y[0]),[int(v) for v in a.layers.split(',')],fan_in=a.fan,p_inh=0.0,theta_choices=tuple(int(v) for v in a.th.split(',')),seed=seed)
    h=train(net,X,Y,epochs=a.ep,eta=a.eta,margin=a.margin,jitter_train=a.jit,rng=np.random.default_rng(seed+100),log_every=5,tau=a.tau,jitter_end=a.jend)
    out.append((h[-1]['acc'],h[-1]['epoch']))
succ=np.mean([o[0]==1.0 for o in out])
print(json.dumps(dict(vars(a),success=succ,mean=float(np.mean([o[0] for o in out])),runs=out)),flush=True)
