import numpy as np, json, argparse
from race_int import IntRaceNet, train_int
from racesim import task
p=argparse.ArgumentParser(); p.add_argument('--task'); p.add_argument('--layers'); p.add_argument('--th')
p.add_argument('--seeds'); p.add_argument('--mode'); p.add_argument('--epochs',type=int,default=1500)
a=p.parse_args(); X,Y=task(a.task); out=[]
for seed in [int(s) for s in a.seeds.split(',')]:
    net=IntRaceNet(len(X[0]),len(Y[0]),[int(v) for v in a.layers.split(',')],fan_in=6,theta_choices=tuple(int(v) for v in a.th.split(',')),seed=seed)
    r=train_int(net,X,Y,epochs=a.epochs,mode=a.mode,rng=np.random.default_rng(seed+100)); r['seed']=seed; out.append(r)
print(json.dumps(dict(vars(a),success=float(np.mean([r['acc']==1.0 for r in out])),mean_acc=float(np.mean([r['acc'] for r in out])),mean_epochs=float(np.mean([r['epochs'] for r in out])),runs=out)),flush=True)
