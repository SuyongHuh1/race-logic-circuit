"""B1-H2 local heating: refA (next to heater) and refB (far) ring counts; frozen accuracy; relearning under heat. Rows: k i q t cntA cntB probe."""
import sys, json, numpy as np
def pv(p):
    v = int(p, 16)
    return dict(nev=(v >> 128) & 0xffff, nfs=(v >> 112) & 0xffff, ep=(v >> 70) & 0x1fff, hits=(v >> 62) & 0xff)
rows = []
for l in open(sys.argv[1]):
    a = l.split()
    if not a: continue
    rows.append(dict(k=a[0], i=int(a[1]), q=int(a[2]), A=int(a[4]), B=int(a[5]), **(pv(a[6]) if a[6] != '0' else {})))
out = {}
for i in sorted({r['i'] for r in rows}):
    g = lambda k: [r for r in rows if r['i'] == i and r['k'] == k]
    R = g('R'); mA = np.mean([r['A'] for r in R]); mB = np.mean([r['B'] for r in R])
    pc = lambda r: (round((r['A'] - mA) / mA * 100, 3), round((r['B'] - mB) / mB * 100, 3))
    acc = lambda r: f"{r['nev'] - r['nfs']}/{r['nev']}"
    S, F, H, B, G, O = g('S'), g('F'), g('H'), g('B'), g('G'), g('O')
    out[i] = dict(H=[pc(r) for r in H], O=[pc(r) for r in O], diff_H_last=round(np.mean([pc(r)[0] - pc(r)[1] for r in H[-5:]]), 3) if H else None,
                  S=(S[0]['ep'], S[0]['hits']) if S else None, F=acc(F[0]) if F else None, H_acc=[acc(r) for r in H],
                  B=(B[0]['ep'], B[0]['hits']) if B else None, G=acc(G[0]) if G else None, O_acc=[acc(r) for r in O])
    print(i, json.dumps(out[i]))
json.dump(out, open(sys.argv[2], 'w'), indent=1)
