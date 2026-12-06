"""R3-S analysis: 10-class system decision from per-class one-vs-rest margins / yes times (validation 50000-59999)."""
import numpy as np, json, glob, sys
sys.path.insert(0, '.'); import mnist_size as M
_, yA = M.load(); yv = yA[50000:60000]
R = [json.loads(l) for l in open('./v3/r3s.jsonl')]
out = {}
for net in ['L1612P3', 'L1212P4', 'L3216']:
    for s in (101, 102):
        for cond in ('ideal', 'measured'):
            fs = [f'./v3/r3s_out/{net}_{cond}_k{k}_s{s}.npz' for k in range(10)]
            try: D = [np.load(f) for f in fs]
            except FileNotFoundError: continue
            Mg = np.stack([d['M'] for d in D], 1); TY = np.stack([d['TY'] for d in D], 1)   # (N,10,P)
            win = Mg > 0; score = win.sum(2); cand = score == score.max(1, keepdims=True)
            j1 = np.where(cand, np.arange(10)[None], 99).argmin(1)
            j2 = TY.min(2).argmin(1)
            tw = np.where(win, TY, 1 << 60).min(2); j1t = np.where(cand, tw, 1 << 62).argmin(1)
            bal = [r[cond]['bal'] for r in R if r['net'] == net and r['seed'] == s]
            out[(net, s, cond)] = dict(J1=float((j1 == yv).mean()), J2=float((j2 == yv).mean()), J1t=float((j1t == yv).mean()), bal_mean=float(np.mean(bal)), bal_min=float(np.min(bal)))
for k, v in out.items(): print(k, {a: round(b * 100, 2) for a, b in v.items()})
for net in ['L1612P3', 'L1212P4', 'L3216']:
    d = [out[(net, s, 'measured')]['J1'] - out[(net, s, 'ideal')]['J1'] for s in (101, 102) if (net, s, 'measured') in out and (net, s, 'ideal') in out]
    if d: print(net, 'measured-ideal J1 (pp):', [round(x * 100, 2) for x in d])
json.dump({f'{a}|{b}|{c}': v for (a, b, c), v in out.items()}, open('./v3/r3s_an.json', 'w'), indent=1)
