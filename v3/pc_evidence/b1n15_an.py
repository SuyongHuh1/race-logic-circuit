"""B1-N v3.0 physical: 10 nets (xor/parity3 net seeds 1-5, placement 1) x 10 jitter seeds; S learn, F frozen re-run, C chance control."""
import sys, json, numpy as np
def pv(p):
    v = int(p, 16)
    return dict(nev=(v >> 128) & 0xffff, nfs=(v >> 112) & 0xffff, nfm=(v >> 96) & 0xffff, done=(v >> 84) & 1, allfire=(v >> 83) & 1,
                ep=(v >> 70) & 0x1fff, hits=(v >> 62) & 0xff, cyc=v & 0xffffffff)
R = {}
for l in open(sys.argv[1]).read().strip().split('\n'):
    p = l.split(); R[(p[0], p[1], int(p[2]))] = pv(p[3])
tags = sorted({k[1] for k in R}); out = {}
for t in tags:
    N = 4 if 'x' in t else 8
    S = [R[('S', t, i)] for i in range(10) if ('S', t, i) in R]; F = [R[('F', t, i)] for i in range(10) if ('F', t, i) in R]
    st = [s['ep'] < 2999 or s['hits'] == N for s in S]; rb = [a and f['nfs'] == 0 for a, f in zip(st, F)]
    eps = [s['ep'] for s, a in zip(S, st) if a]; C = [R[('C', t, i)] for i in range(3) if ('C', t, i) in R]
    out[t] = dict(n=len(S), stopped=sum(st), robust=sum(rb), ep_med=float(np.median(eps)) if eps else None, ep_rng=[min(eps), max(eps)] if eps else None,
                  us_med=float(np.median([s['cyc'] * 0.02 for s, a in zip(S, st) if a])) if eps else None,
                  strict_acc=round(float(np.mean([1 - f['nfs'] / max(f['nev'], 1) for f in F])), 4), flips=sum(f['nfs'] for f in F), evals=sum(f['nev'] for f in F),
                  control=[round(1 - c['nfs'] / max(c['nev'], 1), 3) for c in C], allfire=all(s['allfire'] for s in S + F))
    print(t, out[t])
for task in 'xp':
    ts = [t for t in tags if t.startswith('pn' + task)]
    print(task, 'stopped', sum(out[t]['stopped'] for t in ts), '/', sum(out[t]['n'] for t in ts), 'robust', sum(out[t]['robust'] for t in ts), 'flips', sum(out[t]['flips'] for t in ts), '/', sum(out[t]['evals'] for t in ts))
json.dump(out, open('./v3/pc_evidence/b1n15_fromtxt.json', 'w'), indent=1)
