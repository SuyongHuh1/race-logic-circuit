"""Check every <result>.prov.json in the repository.
1. result_sha256 must equal the SHA-256 of the result file.
2. Each recorded code hash is compared with the file in the repository. `modules`/`files` records list exactly what the run used; every
   difference is reported. `tree` records hash the whole working tree at run time, so only the script(s) named in the command are checked
   strictly (`main_differs`); other tree files that differ were edited later and are listed for information (`tree_later_edits`). Files whose absolute paths were
   rewritten when the repository was assembled are listed in tools/prov_repo_map.json with their original and repository hashes:
   a recorded hash equal to `original_sha256` counts as a match when the repository file hashes to `repo_sha256`.
Usage (from the repository root): python3 tools/check_prov.py"""
import os, json, hashlib, glob, sys, re
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
M = json.load(open(os.path.join(ROOT, 'tools', 'prov_repo_map.json')))
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
rep = {}
for pj in sorted(glob.glob(os.path.join(ROOT, '**', '*.prov.json'), recursive=True)):
    P = json.load(open(pj)); res = pj[:-len('.prov.json')]; r = dict(result_ok=None, code_match=0, code_mapped=0, code_differs=[], code_absent=0)
    cmd = ' '.join(P.get('cmd') or P.get('argv') or []); mains = set(w for w in re.split(r'[\s;&|<>]+', cmd) if w.endswith(('.py', '.sh')))
    if 'result_sha256' in P and os.path.exists(res): r['result_ok'] = sha(res) == P['result_sha256']
    base = os.path.dirname(pj)
    for key in ('modules', 'files', 'tree'):
        for rel, h in (P.get(key) or {}).items():
            cands = [os.path.join(ROOT, rel), os.path.join(base, rel)]
            fp = next((c for c in cands if os.path.isfile(c)), None)
            if fp is None: r['code_absent'] += 1; continue
            cur = sha(fp); mrel = os.path.relpath(fp, ROOT); m = M.get(mrel)
            if cur == h: r['code_match'] += 1
            elif m and m['original_sha256'] == h and m['repo_sha256'] == cur: r['code_mapped'] += 1
            elif key == 'tree' and mrel not in mains and rel not in mains: r.setdefault('tree_later_edits', []).append(mrel)
            else: r['code_differs'].append(mrel)
    rep[os.path.relpath(pj, ROOT)] = r
bad = {k: v for k, v in rep.items() if v['result_ok'] is False or v['code_differs']}
print(json.dumps(dict(n=len(rep), with_problems=len(bad)), indent=1)); print(json.dumps(bad, indent=1))
json.dump(rep, open(os.path.join(ROOT, 'tools', 'check_prov_report.json'), 'w'), indent=1)
