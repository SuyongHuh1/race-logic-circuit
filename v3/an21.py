import json,collections,numpy as np,sys,hashlib
sys.path.insert(0,'./v3'); from rstat import ci
from scipy.stats import wilcoxon
def load(fs):
    D=collections.defaultdict(dict)
    for f in fs:
        for l in open(f):
            if l.startswith('{'): r=json.loads(l); D[r['c']][(r['g'],r['f'])]=r
    return D
def cmp(D,a,b):
    A,B=D[a],D[b]; K=[k for k in A if k in B]
    n,b10,b01,d,lo,hi,p=ci({k:A[k] for k in K},{k:B[k] for k in K})
    both=[k for k in K if A[k]['ok'] and B[k]['ok']]; ea=np.array([A[k]['epochs'] for k in both]); eb=np.array([B[k]['epochs'] for k in both])
    w=wilcoxon(ea,eb).pvalue if (ea!=eb).any() else 1.0
    tb=[k for k in both if k[0] not in('xor','par')]; ta=np.array([A[k]['epochs'] for k in tb]); tbb=np.array([B[k]['epochs'] for k in tb])
    fa=[k for k in K if not A[k]['ok']]
    print(f"{a:9} vs {b:7}: {sum(A[k]['ok'] for k in K)}/{len(K)} vs {sum(B[k]['ok'] for k in K)}, disc {b10}:{b01} p={p:.3g} CI[{lo:.2f},{hi:.2f}] | med {np.median(ea):.0f} vs {np.median(eb):.0f} p={w:.2g} | sum ratio tab {ta.sum()/max(tbb.sum(),1):.3f} all {ea.sum()/eb.sum():.3f} | fails {fa}")
if __name__=='__main__':
    D=load(sys.argv[1].split(',')); ref=sys.argv[2]
    for c in sys.argv[3].split(','): cmp(D,c,ref)
