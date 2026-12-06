import numpy as np
def make(rng, widths, fan, nmin=2, nmax=40):
    """layered net: layer 0 = sources (times given), each cell in layer l>=1 takes `fan` distinct parents from layer l-1."""
    L=[]; 
    for l in range(1,len(widths)):
        par=np.array([rng.choice(widths[l-1],fan,replace=False) for _ in range(widths[l])])
        dly=rng.integers(nmin,nmax+1,size=(widths[l],fan))
        L.append((par,dly))
    return L
def forward(L, x, xi, theta):
    """x: source times; xi: list of jitter arrays (same shape as dly). returns times per layer and cause index per cell."""
    t=[np.asarray(x,float)]; C=[]
    for (par,dly),j in zip(L,xi):
        a=t[-1][par]+dly+j                                   # (w,fan)
        o=np.lexsort((np.broadcast_to(np.arange(a.shape[1]),a.shape),a),axis=1)   # sort by time, ties -> lower index
        c=o[:,theta-1]; t.append(a[np.arange(len(a)),c]); C.append(c)
    return t,C
def causal_path(L,C,o):
    """edges (layer, cell, slot) on causal path from output cell o of last layer"""
    P=[]; cell=o
    for l in range(len(L)-1,-1,-1):
        s=C[l][cell]; P.append((l,cell,s)); cell=L[l][0][cell,s]
    return P[::-1]
