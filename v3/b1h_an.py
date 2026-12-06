"""B1-H analysis: reference ring-oscillator count (2^20 clk window) vs heater on/off; frozen accuracy over time; relearning under heat."""
import sys, json, numpy as np
def pv(p):
    v = int(p, 16)
    return dict(nev=(v >> 128) & 0xffff, nfs=(v >> 112) & 0xffff, done=(v >> 84) & 1, ep=(v >> 70) & 0x1fff, hits=(v >> 62) & 0xff, cyc=v & 0xffffffff)
L = [l.split() for l in open(sys.argv[1]) if l.strip()]
rows = [dict(k=a[0], i=int(a[1]), q=int(a[2]), t=int(a[3]) / 1000, c=int(a[4]), **(pv(a[5]) if a[5] != '0' else {})) for a in L]
base = np.mean([r['c'] for r in rows if r['k'] == 'R' and r['i'] == 0])
out = {'base_count': base, 'seeds': {}}
for i in sorted({r['i'] for r in rows}):
    g = lambda k: [r for r in rows if r['i'] == i and r['k'] == k]
    R, H, O = g('R'), g('H'), g('O')
    mR = np.mean([r['c'] for r in R]); mH = np.mean([r['c'] for r in H[-5:]]) if H else None; mO = np.mean([r['c'] for r in O[-5:]]) if O else None
    d = lambda x: None if x is None else round((x - mR) / mR * 100, 4)
    acc = lambda r: round(1 - r['nfs'] / max(r['nev'], 1), 4)
    S, F, B, G = g('S'), g('F'), g('B'), g('G')
    out['seeds'][i] = dict(R_mean=mR, H_last5_pct=d(mH), O_last5_pct=d(mO),
        H_series_pct=[d(r['c']) for r in H], O_series_pct=[d(r['c']) for r in O],
        S=dict(ep=S[0]['ep'], hits=S[0]['hits']) if S else None, F_acc=acc(F[0]) if F else None,
        H_acc=[acc(r) for r in H], B=dict(ep=B[0]['ep'], hits=B[0]['hits']) if B else None, G_acc=acc(G[0]) if G else None, O_acc=[acc(r) for r in O])
    print(i, json.dumps(out['seeds'][i]))
json.dump(out, open('./v3/b1h.json', 'w'), indent=1)
