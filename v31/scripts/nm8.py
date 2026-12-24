"""S8: N-MNIST E1 (v3.0 mV3p_nR config) with ORDPAD order, resumable per (seed, class). Usage: ORDPAD=0|1 python3 nm/nm8.py <seeds,comma> <outdir> <out.jsonl>"""
import sys, os, json, glob
seeds = [int(s) for s in sys.argv[1].split(',')]; OD = sys.argv[2]; OUT8 = sys.argv[3]
sys.argv = ['nm/nm_run.py', 'E1', str(seeds[0]), '/dev/null']
src = open('nm/nm_run.py').read(); src = src[:src.index("if __name__ == '__main__':")]; exec(compile(src, 'nm/nm_run.py', 'exec'))
TAG = 'o' + os.environ.get('ORDPAD', '0')
def job(a):
    global SEED
    s, k = a; SEED = s
    X, y, itr, iva = load(); net = make()
    f = train_fast(copy.deepcopy(net), X[itr], np.tile((y[itr] == k).astype(np.int64)[:, None], (1, 8)), E, rmode=0, order=1)
    np.savez(f'{OD}/{TAG}_{s}_{k}.npz', d=np.array(f['final']), ep=f['epochs']); return a
if __name__ == '__main__':
    os.makedirs(OD, exist_ok=True); load()
    todo = [(s, k) for s in seeds for k in range(10) if not os.path.exists(f'{OD}/{TAG}_{s}_{k}.npz')]
    print('todo', len(todo), flush=True)
    with Pool(4) as p:
        for a in p.imap_unordered(job, todo): print('done', a, flush=True)
    done = set(json.loads(l)['seed'] for l in open(OUT8)) if os.path.exists(OUT8) else set()
    X, y, itr, iva = load()
    for s in seeds:
        if s in done or not all(os.path.exists(f'{OD}/{TAG}_{s}_{k}.npz') for k in range(10)): continue
        SEED = s; net = make(); R = [np.load(f'{OD}/{TAG}_{s}_{k}.npz') for k in range(10)]
        r = dict(enc='E1', seed=s, ordpad=int(TAG[1]), split='val'); r.update(judge([out_times(net, q['d'], X[iva]) for q in R], y[iva]))
        r['epochs'] = float(np.mean([int(q['ep']) for q in R])); open(OUT8, "a").write(json.dumps(r) + '\n'); print(r, flush=True)
