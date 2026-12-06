"""3-4 stage 1 (model v2.1 = token-rate noise T2 + token-stall boost TSTALL): coordinate search, rules as 3-3 stage 1 (pre-registered in plan doc 3-5)."""
import json, subprocess, os, sys, hashlib, math
sys.path.insert(0, 'v3'); from rstat import ci
from scipy.stats import wilcoxon
import numpy as np
OUT = 'v3/st1v21.jsonl'; LOG = 'v3/st1v21.log'; NF = 270
BASE = dict(w=24, depth='lo', fan=5, th=[3], n_init=[20, 60], M=6, EVM=2, TOKK=3, TOKA=0.2, TOKMIN=2, TLATE=120, GMAX=1, NMAX=127, TSTALL=200)
COORDS = [('M_EVM', [dict(M=m, EVM=e) for m in (3, 4, 6, 9) for e in (1, 2, 3)]),
          ('TOKMIN', [dict(TOKMIN=v) for v in (1, 2, 3)]), ('TOKK', [dict(TOKK=v) for v in (2, 3, 4)]), ('TOKA', [dict(TOKA=v) for v in (0.1, 0.2, 0.4)]), ('n_init', [dict(n_init=v) for v in ([10, 90], [20, 60], [30, 50])]),
          ('TLATE', [dict(TLATE=v) for v in (40, 60, 80, 120, 160)]), ('th', [dict(th=v) for v in ([2], [3], [2, 3], [2, 3, 4])]),
          ('fan', [dict(fan=v) for v in (4, 5, 6)]), ('w', [dict(w=v) for v in (16, 20, 24, 28)]), ('depth', [dict(depth=v) for v in ('lo', 'lo2')]),
          ('GMAX', [dict(GMAX=v) for v in (1, 2, 3)])]
def cost(sp):   # hardware cost proxy (lower = cheaper); neutral params contribute 0
    return (sp['fan'] * sp['w'] * (1 if sp['depth'] == 'lo' else 1.4), len(sp['th']) + (0.5 if max(sp['th']) > 3 else 0), sp['GMAX'], sp['TOKK'])   # T_LATE: cost via cycles
def key(sp): return hashlib.md5(json.dumps(sp, sort_keys=True).encode()).hexdigest()[:10]
def load():
    R = {}
    if os.path.exists(OUT):
        for l in open(OUT):
            if l.startswith('{'): r = json.loads(l); R.setdefault(r['key'], {})[(r['g'], r['f'])] = r
    return R
def ensure(sp):
    k = key(sp); R = load()
    if k in R and len(R[k]) == NF: return R[k]
    if k in R:   # partial: rerun cleanly
        L = [l for l in open(OUT) if not (l.startswith('{') and json.loads(l)['key'] == k)]; open(OUT, 'w').writelines(L)
    env = dict(os.environ, PYTHONPATH='.', EVM=str(sp['EVM']), TOKMODE='2', TOKK=str(sp['TOKK']), TOKA=str(sp['TOKA']), TOKMIN=str(sp['TOKMIN']), TSTALL=str(sp['TSTALL']), SIG0='2', SIG1='0.5',
               TLATE=str(sp['TLATE']), GMAX=str(sp['GMAX']), NMAX=str(sp['NMAX']), NUMBA_CACHE_DIR=f"/tmp/nb_st1v21_{sp['TLATE']}_{sp['GMAX']}_{sp['NMAX']}")
    subprocess.run(['python', 'v3/st1b_run.py', json.dumps(sp), OUT, k], env=env, check=True)
    open(LOG, 'a').write(json.dumps(dict(ran=k, spec=sp)) + '\n')
    return load()[k]
def compare(a, b):
    n, b10, b01, d, lo, hi, p = ci(a, b)
    both = [s for s in a if a[s]['ok'] and b[s]['ok']]
    ea = np.array([a[s]['cycles'] for s in both]); eb = np.array([b[s]['cycles'] for s in both])
    try: wp = wilcoxon(ea, eb).pvalue
    except Exception: wp = 1.0
    if not np.isfinite(wp): wp = 1.0   # identical epochs -> no difference
    return dict(succ=sum(r['ok'] for r in a.values()), base=sum(r['ok'] for r in b.values()), a_only=b10, b_only=b01, diff=d, lo=lo, hi=hi, p=p,
                med_a=float(np.median(ea)), med_b=float(np.median(eb)), wp=wp, m2=sum(r['ok_m2'] for r in a.values()))
cur = dict(BASE); curR = ensure(cur)
for pas in range(1, 4):
    changed = False
    for name, cands in COORDS:
        best = None
        for ch in cands:
            sp = dict(cur); sp.update(ch)
            if sp == cur: continue
            R = ensure(sp); c = compare(R, curR); c.update(coord=name, pass_=pas, cand=ch, cur={k: cur[k] for k in ch})
            sigbetter = c['p'] < 0.05 and c['diff'] > 0
            ni = c['lo'] > -3.0
            faster = c['wp'] < 0.01 and c['med_a'] <= 0.9 * c['med_b']
            notslower = c['wp'] >= 0.01 or c['med_a'] < c['med_b']
            cheaper = cost(sp) < cost(cur); notcostlier = cost(sp) <= cost(cur)
            tier = 3 if sigbetter else 2 if (ni and faster and notcostlier) else 1 if (ni and notslower and cheaper) else 0
            c['tier'] = tier; open(LOG, 'a').write(json.dumps(c) + '\n')
            score = (tier, c['diff'] if tier == 3 else (c['med_b'] - c['med_a']) if tier == 2 else 0)
            if tier > 0 and (best is None or score > best[0]): best = (score, sp, R, ch)
        if best:
            open(LOG, 'a').write(json.dumps(dict(ADOPT=name, pass_=pas, change=best[3], tier=best[0][0])) + '\n')
            cur, curR, changed = best[1], best[2], True
    open(LOG, 'a').write(json.dumps(dict(END_PASS=pas, spec=cur)) + '\n')
    if not changed: break
json.dump(cur, open('v3/spec_st1v21.json', 'w')); open(LOG, 'a').write(json.dumps(dict(FINAL=cur)) + '\n')
