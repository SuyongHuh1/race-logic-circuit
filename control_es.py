"""Control: can the same architecture solve the task at all? (1+1)-ES on delays."""
import numpy as np, time, copy
from racesim import RaceNet, task
def loss(net, X, Y, m=0.3):
    L=0; acc=0
    for x,y in zip(X,Y):
        t,_=net.forward(x)
        ok=True
        for b,yb in enumerate(y):
            n1,n0=net.out_nodes[2*b],net.out_nodes[2*b+1]
            r,w=(n1,n0) if yb else (n0,n1)
            mg=t[w]-t[r]
            if not mg>0: ok=False
            L+=max(0.0, m-mg) if np.isfinite(mg) else (0 if mg>0 else 10)
        acc+=ok
    return L, acc/len(X)
if __name__ == "__main__":
  pass
for name,layers,fi,th in []:# [('xor',[16,16],4,(1,2)),('parity3',[32,32],6,(1,2,3)),('parity4',[32,32],6,(1,2,3,4)),('adder2',[32,32],6,(1,2,3,4))]:
    X,Y=task(name); res=[]; t0=time.time()
    for seed in range(5):
        net=RaceNet(len(X[0]),len(Y[0]),layers,fan_in=fi,p_inh=0.0,theta_choices=th,seed=seed)
        rng=np.random.default_rng(seed)
        L,acc=loss(net,X,Y); it=0
        while it<3000 and acc<1.0:
            it+=1
            saved=[d.copy() for d in net.dly]
            for c in range(net.n_cells):
                mask=rng.random(len(net.dly[c]))<0.05
                net.dly[c][mask]=np.clip(net.dly[c][mask]+rng.normal(0,0.7,mask.sum()),*net.d_lim)
            L2,acc2=loss(net,X,Y)
            if L2<=L: L,acc=L2,acc2
            else: net.dly=saved
        res.append((round(acc,3),it))
    print(name,res,f"{time.time()-t0:.0f}s",flush=True)
