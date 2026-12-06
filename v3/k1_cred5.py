"""Audit follow-up (12-06): the arrival-order credit path restricted to the theta-th edge (CRED=5) must equal exact credit (CRED=0) bit for bit.
Digits v3.0 (dH_base), seeds 101-103, 60 epochs; compares all final delays, epochs and token frames."""
import sys, os, json, subprocess
if len(sys.argv) > 1:   # worker: python3 v3/k1_cred5.py <CRED> <seed>
    sys.argv = ['s3d21.py', 'dH_base', '/dev/null'] + sys.argv[1:]
    import importlib.util
    cred, seed = sys.argv[3], int(sys.argv[4]); sys.argv = sys.argv[:3]
    spec = importlib.util.spec_from_file_location('cfgmod', './v3/s3d21.py')
    src = open('./v3/s3d21.py').read(); src = src[:src.index("cond, out = sys.argv[1], sys.argv[2]")]
    ns = {}; exec(compile(src, 's3d21_cfg', 'exec'), ns); cfg = ns['C']['dH_base']
    os.environ.update(cfg['env']); os.environ['CRED'] = cred
    sys.path.insert(0, '.')
    import numpy as np, copy, dgray as d
    from golden import GoldenNet
    from digits import onehot
    from fasthw_q15 import train_fast
    net = GoldenNet(64, 10, cfg['L'], fan_in=cfg['fan'], seed=seed, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 4))
    X = d.Xg(cfg['g']); r = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), 60, rmode=cfg['rmode'], order=1, margin=cfg['margin'])
    print(json.dumps(dict(final=[int(v) for v in r['final']], tok=int(r['tok_frames']), epochs=int(r['epochs']), sframes=int(r.get('sleep_frames', 0)))))
else:
    res = {}
    for s in (101, 102, 103):
        A = json.loads(subprocess.run([sys.executable, __file__, '0', str(s)], capture_output=True, text=True, check=True).stdout.strip().split('\n')[-1])
        B = json.loads(subprocess.run([sys.executable, __file__, '5', str(s)], capture_output=True, text=True, check=True).stdout.strip().split('\n')[-1])
        res[s] = dict(n=len(A['final']), equal_delays=sum(a == b for a, b in zip(A['final'], B['final'])), same_tok=A['tok'] == B['tok'], same_sleep=A['sframes'] == B['sframes'], tok=A['tok'])
        print(s, res[s], flush=True)
    json.dump(res, open('./v3/k1_cred5.json', 'w'), indent=1)
