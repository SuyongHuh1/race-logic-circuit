"""Analyse v1.4 (pv14) and v1.5 (pv15) physical board runs side by side."""
import json, numpy as np, sys
from scipy.stats import wilcoxon
def pv(p):
    v = int(p, 16)
    return dict(nev=(v >> 128) & 0xffff, nfs=(v >> 112) & 0xffff, nfm=(v >> 96) & 0xffff, done=(v >> 84) & 1, allfire=(v >> 83) & 1,
                ep=(v >> 70) & 0x1fff, hits=(v >> 62) & 0xff, h0=(v >> 54) & 0xff, ntok=(v >> 38) & 0xffff, cyc=v & 0xffffffff)
out = {}
import os
for F_, T, N, name in [('pv14', 'pwx', 4, 'XOR [16,16] v1.4'), ('pv14', 'pwp', 8, 'parity3 [16,16,16] v1.4'), ('pv15', 'pfx', 4, 'XOR [12,12] v1.5'), ('pv15', 'pfp', 8, 'parity3 [12,12,12] v1.5'), ('pv15k6', 'pgx', 4, 'XOR [12,12] v1.5 KM6'), ('pv15k6', 'pgp', 8, 'parity3 [12,12,12] v1.5 KM6'), ('pv3', 'phx', 4, 'XOR [12,12] v3.0'), ('pv3', 'php', 8, 'parity3 [12,12,12] v3.0')]:
    try: L = open(f'./fpga_runs/{F_}_{T}.txt').read().strip().split('\n')
    except Exception as e: print(T, 'missing'); continue
    R = {}
    for l in L:
        p = l.split()
        if p[0] == 'D': continue
        R[(p[0], p[1], int(p[2]))] = pv(p[3])
    res = {}
    for P in '12':
        S = [R[k] for k in sorted(R) if k[0] == 'S' and k[1] == P]; F = [R[('F', P, k[2])] for k in sorted(R) if k[0] == 'S' and k[1] == P]
        stopped = [s['ep'] < 2999 or s['hits'] == N for s in S]
        robust = [st and f['nfs'] == 0 for st, f in zip(stopped, F)]; robust_m = [st and f['nfm'] == 0 for st, f in zip(stopped, F)]
        strict_acc = [1 - f['nfs'] / max(f['nev'], 1) for f in F]; marg_acc = [1 - f['nfm'] / max(f['nev'], 1) for f in F]
        eps = np.array([s['ep'] for s, st in zip(S, stopped) if st]); us = np.array([s['cyc'] * 0.02 for s, st in zip(S, stopped) if st])
        C = [R[k] for k in sorted(R) if k[0] == 'C' and k[1] == P]
        res[P] = dict(n=len(S), stopped=int(sum(stopped)), robust=int(sum(robust)), robust_margin=int(sum(robust_m)), ep_med=float(np.median(eps)) if len(eps) else None,
                      ep_range=[int(eps.min()), int(eps.max())] if len(eps) else None, us_med=float(np.median(us)) if len(us) else None,
                      evals_per_run=int(np.median([f['nev'] for f in F]) / N), flips_total=int(sum(f['nfs'] for f in F)), evals_total=int(sum(f['nev'] for f in F)),
                      strict_acc_mean=float(np.mean(strict_acc)), margin_acc_mean=float(np.mean(marg_acc)), allfire=all(s['allfire'] for s in S + F),
                      control_acc=[round(1 - c['nfs'] / max(c['nev'], 1), 3) for c in C])
        print(name, 'P' + P, json.dumps(res[P]))
    tr = {}
    for d in ['1>2', '2>1']:
        Tt = [R[('T', d, i)] for i in range(10)]; V = [R[('V', d, i)] for i in range(10)]; G = [R[('G', d, i)] for i in range(10)]
        dst = d[2]; Sc = [R[('S', dst, i)] for i in range(10)]
        tr[d] = dict(transfer_acc=[round(1 - t['nfs'] / max(t['nev'], 1), 3) for t in Tt], recov_ep=[v['ep'] for v in V],
                     recov_solved=sum(v['hits'] == N for v in V), after_acc=[round(1 - g['nfs'] / max(g['nev'], 1), 3) for g in G], scratch_ep=[s['ep'] for s in Sc])
        print(name, d, json.dumps(tr[d]))
    ta = np.array(tr['1>2']['transfer_acc'] + tr['2>1']['transfer_acc'])
    va = np.array(tr['1>2']['recov_ep'] + tr['2>1']['recov_ep']); sa = np.array(tr['1>2']['scratch_ep'] + tr['2>1']['scratch_ep'])
    p = wilcoxon(va, sa, alternative='less').pvalue if np.any(va != sa) else None
    print(name, 'transfer mean acc %.3f, 100%% kept %d/20; recovery ep median %s vs scratch %s, Wilcoxon one-sided p=%s' % (ta.mean(), int((ta == 1).sum()), np.median(va), np.median(sa), p))
    out[T] = dict(learn=res, transfer=tr, transfer_mean=float(ta.mean()), kept=int((ta == 1).sum()), recov_med=float(np.median(va)), scratch_med=float(np.median(sa)), p=p)
json.dump(out, open('v3/pv3_res.json', 'w'), indent=1)
