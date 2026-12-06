import json, glob, numpy as np
for f in sorted(glob.glob('meth/*.jsonl')):
    R=[json.loads(l) for l in open(f)]
    s=[r for r in R if r['solved']]; mm=np.array([r['min_margin'] for r in s]); fr=np.array([r['flip_rate'] for r in s])
    st=np.array([r['stop'] for r in s])
    print(f"{f:28s} n={len(R)} solved {len(s)}/{len(R)} stop med {np.median(st):.0f} | min margin med {np.median(mm):.0f} ps, <100ps {np.mean(mm<100)*100:.0f}%, <200ps {np.mean(mm<200)*100:.0f}% | runs with any flip {np.mean(fr>0)*100:.0f}%, mean flip/eval {fr.mean()*100:.2f}%")
