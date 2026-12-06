"""V11: compare each provenance rerun with the file it replaced (kept as v3/v11_prev/<file>.prev). Repo root.
A file with no earlier copy counts as a failure, so MATCH requires every listed file to be compared."""
import os
import json, sys
def rows(f):
    out = {}
    for l in open(f):
        if not l.strip().startswith('{'): continue
        r = json.loads(l); k = (r.get('c'), r.get('seed'), r.get('g'), r.get('f'), r.get('task'), r.get('tseed'))
        out[json.dumps(k)] = r
    return out
ok = True; n_cmp = 0
for f in sys.argv[1:]:
    pf = os.path.join('v3', 'v11_prev', f + '.prev')
    if not os.path.exists(pf): print(f, 'no earlier copy:', pf); ok = False; continue
    old = open(pf).read(); n_cmp += 1
    if f.endswith('.json'):
        a, b = json.loads(old), json.load(open(f)); same = a == b
        print(f, 'identical' if same else 'DIFFERENT'); ok &= same; continue
    A, B = rows(pf), rows(f)
    diff = [k for k in A if k in B and A[k] != B[k]]
    miss = [k for k in A if k not in B]; extra = [k for k in B if k not in A]
    print(f, f'{len(A)} old rows, {len(B)} new rows, {len(diff)} differ, {len(miss)} missing, {len(extra)} extra')
    for k in diff[:5]: print('  DIFF', k, {x: (A[k][x], B[k].get(x)) for x in A[k] if A[k][x] != B[k].get(x)})
    ok &= not diff and not miss and not extra
print('V11', f'{n_cmp} files compared,', 'MATCH' if ok and n_cmp else 'MISMATCH')
sys.exit(0 if ok and n_cmp else 1)
