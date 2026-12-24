"""ONE-TIME test-split evaluation (58,982 rows) of the S11 logic suite delays. Env TLATE must match the rows evaluated.
Usage (repo root): TLATE=<t> python3 v31/scripts/testeval11.py <logic5.jsonl> <out.jsonl>"""
import sys, os, json, numpy as np
inp, out = sys.argv[1], sys.argv[2]
os.environ.setdefault('NUMBA_CACHE_DIR', '/tmp/nbc_TL' + os.environ['TLATE'])
sys.argv = [sys.argv[0], '/dev/null', 'S0', '101']
exec(open('v31/scripts/logic_arch.py').read().split("def job(a):")[0])
TE = np.setdiff1d(np.arange(65536), np.concatenate([TR, DEV]))
done = set()
if os.path.exists(out):
    for l in open(out): q = json.loads(l); done.add(q['delays'])
for l in open(inp):
    q = json.loads(l)
    if q['TLATE'] != T_LATE or q['delays'] in done or q.get('full'): continue
    ex = dict(kv.split('=') for kv in q['extra'].split(';') if kv)
    fan = int(ex.get('FAN', BASE['fan']))
    net = GoldenNet(16, P, q['L'], fan_in=fan, seed=q['seed'], skip=False, disjoint_out='all', out_fan_in=BASE['ofan'], out_theta=BASE['oth'], n_init=tuple(q['n_init']))
    d = np.load(f"v31/delays/{q['delays']}.npy").astype(np.int64); assert len(d) == q['edges'], (len(d), q['edges'])
    y = np.asarray(TASKS[q['task']]).astype(np.int64)
    pv, ms = decide(out_times(net, d, X[TE])); pva, _ = decide(out_times(net, d, X))
    r = dict(task=q['task'], seed=q['seed'], L=q['L'], TLATE=T_LATE, extra=q['extra'], edges=q['edges'], delays=q['delays'],
             dev_pv=q['dev_pv'], train_pv=q['train_pv'], test_pv=float((pv == y[TE]).mean()), test_ms=float((ms == y[TE]).mean()), ntest=int(len(TE)), full_errors=int((pva != y).sum()))
    open(out, 'a').write(json.dumps(r) + '\n')
print('ok', flush=True)
