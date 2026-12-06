import json, sys
sys.argv=['x']; src = open('v3/st1b_driver.py').read().split("cur = dict(BASE)")[0]; exec(src)
cur = json.load(open('v3/spec_st1b.json')); curR = ensure(cur)
for ch in (dict(SIG0=1.5), dict(SIG0=1.0), dict(SIG0=0.1, SIG1=0.1)):
    sp = dict(cur); sp.update(ch); R = ensure(sp); c = compare(R, curR); c.update(cand=ch)
    open('v3/st1b_edge.log', 'a').write(json.dumps(c) + '\n'); print(json.dumps(c))
