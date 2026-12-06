"""V11: compare each provenance rerun with the file it replaced (kept as <file>.prev). Repo root."""
import json, sys
def rows(f):
    out = {}
    for l in open(f):
        if not l.strip().startswith('{'): continue
        r = json.loads(l); k = (r.get('c'), r.get('seed'), r.get('g'), r.get('f'), r.get('task'), r.get('tseed'))
        out[json.dumps(k)] = r
    return out
ok = True
for f in sys.argv[1:]:
    try: old = open(f + '.prev').read()
    except FileNotFoundError: print(f, 'no .prev (not re-run yet)'); continue
    if f.endswith('.json'):
        a, b = json.loads(old), json.load(open(f)); same = a == b
        print(f, 'identical' if same else 'DIFFERENT'); ok &= same; continue
    A, B = rows(f + '.prev'), rows(f)
    diff = [k for k in A if k in B and A[k] != B[k]]
    miss = [k for k in A if k not in B]; extra = [k for k in B if k not in A]
    print(f, f'{len(A)} old rows, {len(B)} new rows, {len(diff)} differ, {len(miss)} missing, {len(extra)} extra')
    for k in diff[:5]: print('  DIFF', k, {x: (A[k][x], B[k].get(x)) for x in A[k] if A[k][x] != B[k].get(x)})
    ok &= not diff and not miss and not extra
print('V11', 'MATCH' if ok else 'MISMATCH')
