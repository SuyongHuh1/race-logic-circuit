import json, collections, numpy as np, sys
def load(f):
    R = json.load(open(f)); return R
def summarize(R, keys):
    c = collections.defaultdict(list)
    for r in R: c[tuple(r.get(k) for k in keys)].append(r)
    return c
for f, keys in [('v12test.json', ('set', 'v', 'g')), ('p25_results.json', ('variant', 'group')), ('fb.json', ('v',)), ('fb2.json', None)]:
    try: old = load(f); new = load('v2/' + f)
    except Exception as e: print(f, 'skip', e); continue
    if keys is None: print(f, 'old sample', json.dumps(old if isinstance(old, dict) else old[:2])[:300]); print(f, 'new sample', json.dumps(new if isinstance(new, dict) else new[:2])[:300]); continue
    so, sn = summarize(old, keys), summarize(new, keys)
    print('=====', f)
    for k in sorted(so, key=str):
        o, n = so[k], sn.get(k, [])
        okk = lambda L: sum(bool(r.get('ok')) for r in L)
        print(' ', k, f"old {okk(o)}/{len(o)}  v2 {okk(n)}/{len(n)}  | v2 at-cap {sum(1 for r in n if not r.get('ok'))}")
