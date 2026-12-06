import numpy as np, golden, p2_cov
from racesim import task
from golden import GoldenNet, train_hw
cov, route = p2_cov.cov, p2_cov.route
for name, layers, ninit, tk in [('A',[3,24],(20,60),'adder2'),('B',[3,24],(185,200),'adder2'),
                                ('C',[2,12],(185,200),'parity3'),('D',[4,4],(150,200),'adder2')]:
    X, Y = task(tk)
    for s in [0,1]:
        for k in cov: cov[k]=0
        net = GoldenNet(len(X[0]), len(Y[0]), layers, fan_in=6, theta_choices=(1,2,3), seed=s, n_init=ninit)
        r = train_hw(net, X, Y, epochs=200)
        print(name, tk, layers, ninit, s, r['epochs'], r['acc'], cov, flush=True)
