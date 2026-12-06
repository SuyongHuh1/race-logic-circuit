import json, glob, numpy as np
rows=[]
for t in ['xor','parity3','parity4']:
  for r in ['zero','mq600','quiet','quiet3','evalk','rep3','consol']:
    f=f'v3/meth14/{t}_{r}.jsonl'
    try: R=[json.loads(l) for l in open(f)]
    except: continue
    if not R: continue
    s=[x for x in R if x['solved']]
    st=np.array([x['end_ep'] for x in R]); acc=np.array([x['acc_nf'] for x in R])
    true_ok=[x for x in s if x['acc_nf']==1.0]
    mm=np.array([x['min_margin'] for x in s]) if s else np.array([np.nan])
    f30=np.array([x['flip30'] for x in s]) if s else np.array([np.nan]); f90=np.array([x['flip90'] for x in s]) if s else np.array([np.nan])
    print(f"{t:8s} {r:7s} n={len(R):2d} stopped {len(s):2d} | stopped but not 100% noise-free {len(s)-len(true_ok):2d} | end ep med {np.median(st):5.0f} | min margin med {np.nanmedian(mm):6.0f} ps | flip/eval @30ps {np.nanmean(f30)*100:5.2f}% (runs>0: {np.mean(f30>0)*100:3.0f}%) @90ps {np.nanmean(f90)*100:5.2f}%")
