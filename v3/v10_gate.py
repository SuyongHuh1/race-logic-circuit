"""V10 gate: with RRES unset, rerun rows must equal the stored ones (all recorded fields)."""
import json, sys
def _j(l):
    try: return json.loads(l)
    except ValueError: return {}
def rows(f, c, key='seed'):
    return {r[key]: r for r in (_j(l) for l in open(f) if l.strip()) if r.get('c') == c}
ok = True
for c, old in (('dH_base', 'v3/hw3_d.jsonl'), ('dfin', 'v3/s3d21.jsonl')):
    A = rows(old, c); B = rows('v3/v10_gate_d.jsonl', c)
    for s, b in B.items():
        a = A[s]; d = {k: (a[k], b[k]) for k in b if k in a and a[k] != b[k]}
        if d: ok = False; print('DIFF', c, s, d)
    print(c, len(B), 'rows checked')
if len(sys.argv) > 1:
    A = rows('v3/s3m21.jsonl', 'mV3p_nR'); B = rows('v3/v10_gate_m.jsonl', 'mV3p_nR')
    for s, b in B.items():
        a = A[s]; d = {k: (a[k], b[k]) for k in b if k in a and a[k] != b[k]}
        if d: ok = False; print('DIFF m', s, d)
    print('mV3p_nR', len(B), 'rows checked')
print('GATE', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
