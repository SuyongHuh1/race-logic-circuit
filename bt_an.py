import sys, json, numpy as np
from scipy.stats import wilcoxon
def pv(p):
    v=int(p,16); return dict(done=(v>>84)&1,allfire=(v>>83)&1,ep=(v>>70)&0x1fff,hits=(v>>62)&0xff,h0=(v>>54)&0xff,cyc=v&0xffffffff)
res={}
for T,N in [('tx',4),('tp',8)]:
    try: L=open(f'./fpga_runs/bt_{T}.txt').read().strip().split('\n')
    except Exception: continue
    S={};R={};Tr={};V={};D={}
    for l in L:
        p=l.split()
        if p[0]=='D': D[(p[1],int(p[2]))]=list(map(int,p[3:])); continue
        k=(p[1],int(p[2])); r=pv(p[3]); {'S':S,'R':R,'T':Tr,'V':V}[p[0]][k]=r
    print(T,'lines',len(L))
    for P in '12':
        s=[S[k] for k in S if k[0]==P]; r=[R[k] for k in R if k[0]==P]
        print(f' P{P} scratch solved {sum(x["hits"]==N for x in s)}/{len(s)} ep med {np.median([x["ep"] for x in s]) if s else None}; self-reload frozen h0 {[x["h0"] for x in r]} allfire {all(x["allfire"] for x in s+r)}')
    if Tr:
        for d in ['1>2','2>1']:
            t=[Tr[k] for k in sorted(Tr) if k[0]==d]; v=[V[k] for k in sorted(V) if k[0]==d]
            if not t: continue
            dst=d[2]; sc=[S[(dst,k[1])] for k in sorted(V) if k[0]==d]
            print(f' {d}: transfer frozen h0 {[x["h0"] for x in t]} | recovery solved {sum(x["hits"]==N for x in v)}/{len(v)} ep {[x["ep"] for x in v]} vs scratch {[x["ep"] for x in sc]}')
        # delay differences between placements' learned solutions
        dd=[np.abs(np.array(D[('1',i)])-np.array(D[('2',i)])).mean() for i in range(10) if ('1',i) in D and ('2',i) in D]
        print(' mean |D1-D2| per edge', np.round(dd,2))
        va=[V[k]['ep'] for k in sorted(V)]; sa=[S[(k[0][2],k[1])]['ep'] for k in sorted(V)]
        if len(va)>=5:
            print(' recovery vs scratch: median %s vs %s'%(np.median(va),np.median(sa)), 'wilcoxon one-sided p=%.4g'%wilcoxon(va,sa,alternative='less').pvalue if any(a!=b for a,b in zip(va,sa)) else '')
    res[T]=dict(S={f'{k[0]}_{k[1]}':v for k,v in S.items()},R={f'{k[0]}_{k[1]}':v for k,v in R.items()},T={f'{k[0]}_{k[1]}':v for k,v in Tr.items()},V={f'{k[0]}_{k[1]}':v for k,v in V.items()})
json.dump(res,open('bt_res.json','w'))
