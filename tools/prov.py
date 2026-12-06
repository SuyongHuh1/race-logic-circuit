"""Provenance record: call prov.write(result_path) at the end of a run (or `python3 tools/prov.py <result> -- <cmd...>`).
Writes <result>.prov.json with command, time, selected env vars, and SHA-256 of every local module loaded
(plus any extra files such as RTL) so that each result can be tied to the exact code that produced it."""
import os, sys, json, hashlib, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ENV_KEYS = ('THETA', 'GMAX', 'NMAX', 'NMIN', 'SIG0', 'SIG1', 'EVM', 'TLATE', 'MARGIN', 'TOKMODE', 'TOKK', 'TOKMIN', 'TSTALL', 'ROT', 'SLEEP',
            'KS', 'SLEND', 'V3CELL', 'V3SLEEP', 'WAKEK', 'SLEEPK', 'RSHARED', 'ORDER', 'NW', 'CW', 'AW', 'ACCW', 'CRED', 'HB', 'HM',
            'NTAP', 'WIN', 'PHYS_V3', 'PHYS_V14', 'PHYS_V15', 'PHYS_SLEEP', 'PHYS_KS', 'PHYS_SLEND', 'PHYS_KM', 'PHYS_KE', 'PHYS_L', 'MNIST_DIR', 'NM_VER', 'RRES', 'NE_T', 'SCAP')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        h.update(f.read())
    return h.hexdigest()


def local_modules():
    out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        if f and os.path.abspath(f).startswith(ROOT) and f.endswith('.py'):
            out[os.path.relpath(os.path.abspath(f), ROOT)] = sha(f)
    main = getattr(sys.modules.get('__main__'), '__file__', None)
    if main and os.path.exists(main):
        out[os.path.relpath(os.path.abspath(main), ROOT)] = sha(main)
    return out


def write(result_path, extra_files=()):
    rec = dict(result=result_path, time=time.strftime('%Y-%m-%d %H:%M:%S %z'), argv=sys.argv, cwd=os.getcwd(),
               python=sys.version.split()[0], env={k: os.environ[k] for k in ENV_KEYS if k in os.environ},
               modules=local_modules(), files={f: sha(f) for f in extra_files if os.path.exists(f)})
    if os.path.exists(result_path):
        rec['result_sha256'] = sha(result_path)
    json.dump(rec, open(result_path + '.prov.json', 'w'), indent=1)
    return rec


if __name__ == '__main__':
    import subprocess
    res = sys.argv[1]; cmd = sys.argv[sys.argv.index('--') + 1:]
    t0 = time.time(); r = subprocess.run(cmd)
    files = [c for c in cmd if os.path.exists(c)]
    for c in cmd:   # hash every local .py the command names, plus everything it imports is unknown from outside: hash the tree
        pass
    rec = dict(result=res, time=time.strftime('%Y-%m-%d %H:%M:%S %z'), cmd=cmd, returncode=r.returncode, seconds=round(time.time() - t0, 1),
               env={k: os.environ[k] for k in ENV_KEYS if k in os.environ},
               tree={os.path.relpath(os.path.join(d, f), ROOT): sha(os.path.join(d, f))
                     for d, _, fs in os.walk(ROOT) if '__pycache__' not in d and '/pre_v2' not in d and '/fpga_runs' not in d
                     for f in fs if f.endswith(('.py', '.v'))})
    if os.path.exists(res):
        rec['result_sha256'] = sha(res)
    json.dump(rec, open(res + '.prov.json', 'w'), indent=1)
    sys.exit(r.returncode)
