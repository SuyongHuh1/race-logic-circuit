"""Negative controls for the fault RTL check: mutated RTL must be detected (p2 mismatch)."""
import json, fault_rtl, shutil
orig = open('rtl/race_cell2f.v').read()
M = {'dead_passes_token': ("assign tok_out = (bstep && !dead) ? gc : 4'sd0;", "assign tok_out = bstep ? gc : 4'sd0;"),
     'stuck_updates': ("&& !dead && !stk[cause]) n[cause]", "&& !dead) n[cause]")}
try:
    for name, (a, b) in M.items():
        assert orig.count(a) == 1
        open('rtl/race_cell2f.v', 'w').write(orig.replace(a, b))
        r = fault_rtl.check(0, 'dead' if name.startswith('dead') else 'stuck')
        print(name, json.dumps(r, default=str), flush=True)
finally:
    open('rtl/race_cell2f.v', 'w').write(orig)
