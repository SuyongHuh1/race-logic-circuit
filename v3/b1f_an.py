import sys, json, numpy as np
def pv(p):
    v = int(p, 16)
    return dict(nev=(v >> 128) & 0xffff, nfs=(v >> 112) & 0xffff, nfm=(v >> 96) & 0xffff, done=(v >> 84) & 1, allfire=(v >> 83) & 1, ep=(v >> 70) & 0x1fff, hits=(v >> 62) & 0xff, cyc=v & 0xffffffff)
R = {}
for l in open(sys.argv[1]).read().strip().split('\n'):
    p = l.split()
    if p[0] == 'DB': continue
    R[(p[0], int(p[1]), int(p[2]))] = pv(p[3])
sim = json.load(open('v3/b1f_sim.json')); out = {}
for fs, kind in ((1, 'dead10'), (2, 'stuck10'), (3, 'stuck20')):
    rows = []
    for i in range(10):
        S, A, B, G, C = (R[(k, fs, i)] for k in 'SABGC')
        rows.append(dict(i=i, S_ep=S['ep'], S_ok=S['hits'] == 8, A=round(8 * (1 - A['nfs'] / A['nev'])), A_acc=1 - A['nfs'] / A['nev'], B_ep=B['ep'], B_ok=B['hits'] == 8, G_flips=G['nfs'], G_nev=G['nev'], C_ep=C['ep'], C_ok=C['hits'] == 8, B_us=B['cyc'] * 0.02))
    sm = [r for r in sim if r['kind'] == kind]
    o = dict(S_ok=sum(r['S_ok'] for r in rows), A_mean=float(np.mean([r['A_acc'] for r in rows]) * 8), B_ok=sum(r['B_ok'] for r in rows), B_robust=sum(r['B_ok'] and r['G_flips'] == 0 for r in rows),
             B_ep_med=float(np.median([r['B_ep'] for r in rows if r['B_ok']])), B_ep=[r['B_ep'] for r in rows], B_us_med=float(np.median([r['B_us'] for r in rows])), C_ok=sum(r['C_ok'] for r in rows), C_ep_med=float(np.median([r['C_ep'] for r in rows if r['C_ok']])),
             sim_A_mean=float(np.mean([r['A'] for r in sm])), sim_B_ep_med=float(np.median([r['B_ep'] for r in sm])), sim_C_ep_med=float(np.median([r['C_ep'] for r in sm])), allfire_S=all(R[('S', fs, i)]['allfire'] for i in range(10)))
    out[kind] = dict(summary=o, rows=rows); print(kind, o)
json.dump(out, open('v3/b1f_board.json', 'w'), indent=1)
