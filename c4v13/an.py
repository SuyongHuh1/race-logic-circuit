import json, math, numpy as np, sys
from scipy.stats import binomtest, wilcoxon
R=[json.loads(l) for l in open('c4v13/res.jsonl') if l.startswith('{')]
def get(tk,E,ra,o):
    d={r['seed']:r for r in R if r['task'].startswith(tk) and r['E']==E and r['rand']==ra and r['order']==o}
    return d
def paired(a,b):  # a proposed, b control; returns diff, CI (Newcombe paired/Tango-ish via Wald+cc fallback), mcnemar p
    S=sorted(set(a)&set(b)); n=len(S)
    b10=sum(a[s]['stop'] and not b[s]['stop'] for s in S); b01=sum(b[s]['stop'] and not a[s]['stop'] for s in S)
    p=binomtest(b10,b10+b01).pvalue if b10+b01 else 1.0
    d=(b10-b01)/n
    # Newcombe method 10 for paired proportions
    A=sum(a[s]['stop'] and b[s]['stop'] for s in S); pa=(A+b10)/n; pb=(A+b01)/n
    def wil(k,z=1.96):
        p_=k/n;den=1+z*z/n;c=(p_+z*z/(2*n))/den;h=z*math.sqrt(p_*(1-p_)/n+z*z/(4*n*n))/den;return c-h,c+h
    l1,u1=wil(A+b10);l2,u2=wil(A+b01)
    C=n-A-b10-b01
    den=math.sqrt((A+b10)*(C+b01)*(A+b01)*(C+b10))
    phi=0 if den==0 else (A*C-b10*b01)/den
    dl=math.sqrt(max(0,(pa-l1)**2-2*phi*(pa-l1)*(u2-pb)+(u2-pb)**2))
    du=math.sqrt(max(0,(u1-pa)**2-2*phi*(u1-pa)*(pb-l2)+(pb-l2)**2))
    return n,b10,b01,round(100*d,1),round(100*(d-dl),1),round(100*(d+du),1),p
def ep(a,b):
    S=[s for s in set(a)&set(b) if a[s]['stop'] and b[s]['stop']]
    x=[a[s]['epochs'] for s in S];y=[b[s]['epochs'] for s in S]
    try: p=wilcoxon(x,y).pvalue
    except Exception: p=float('nan')
    return np.median(x),np.median(y),len(S),p
for tk,E in [('parity3',1500),('r5x2',1500),('r5x2',3000)]:
    C={c:get(tk,E,*c) for c in [('xorshift','stride'),('numpy','stride'),('xorshift','shuffle'),('numpy','shuffle'),('xorshift','seq')]}
    if not all(len(v)==40 for v in C.values()): print(tk,E,'incomplete',{k:len(v) for k,v in C.items()}); continue
    print('==',tk,E)
    for c,v in C.items():
        st=[r for r in v.values() if r['stop']]
        print(c,'stop',len(st),'/40','cap',40-len(st),'medep',np.median([r['epochs'] for r in st]),'meanstrict',round(100*np.mean([r['strict'] for r in v.values()]),2),'meanmarg',round(100*np.mean([r['marg'] for r in v.values()]),2),'false',sum(r['strict']<1 for r in st),'failstrict',sorted(r['strict'] for r in v.values() if not r['stop']))
    P=C[('xorshift','stride')]
    for name,a,b in [('PRIMARY proposed vs ideal',P,C[('numpy','shuffle')]),('rand@stride xs vs np',P,C[('numpy','stride')]),('rand@shuffle xs vs np',C[('xorshift','shuffle')],C[('numpy','shuffle')]),('order@xs stride vs shuffle',P,C[('xorshift','shuffle')]),('order@np stride vs shuffle',C[('numpy','stride')],C[('numpy','shuffle')]),('ref xs seq vs stride',C[('xorshift','seq')],P)]:
        print(name,'n,a_only,b_only,diff%p,CIlo,CIhi,McNemar p =',paired(a,b),'| epochs med a,b,n,Wilcoxon p =',ep(a,b))
