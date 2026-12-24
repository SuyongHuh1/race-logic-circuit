"""MNIST mV3p_nR (v3.0 MNIST final) with ORDPAD order, resumable per (seed, class); then val (50000-59999) and ONE-TIME official test (10k).
Usage (repo root): ORDPAD=0|1 python3 mn8.py <seeds,comma> <findir> <out.jsonl>"""
import sys, os, json, copy
seeds = [int(s) for s in sys.argv[1].split(',')]; OD = sys.argv[2]; OUT8 = sys.argv[3]
sys.argv = ['v3/s3m21.py', 'mV3p_nR', str(seeds[0]), '/dev/null']
src = open('v3/s3m21.py').read(); src = src[:src.index("if __name__ == '__main__':")] if "if __name__ == '__main__':" in src else src[:src.index("def one(")]
exec(compile(src, 'v3/s3m21.py', 'exec'))
TAG = 'o' + os.environ.get('ORDPAD', '0')
XA, yA = M.load(); r7 = np.random.default_rng(7); perm7 = r7.permutation(50000); tr = np.sort(perm7[:4096]); va = np.arange(50000, 60000)
def job(a):
    s, k = a; net = make(s)
    f = train_fast(copy.deepcopy(net), XA[tr], np.tile((yA[tr] == k).astype(np.int64)[:, None], (1, 8)), cfg['E'], rmode=cfg['rmode'], order=1)
    np.savez(f'{OD}/{TAG}_{s}_{k}.npz', d=np.array(f['final']), ep=f['epochs']); return a
def judge(net, F, X, y):
    TY, TN = [], []
    for k in range(10):
        T = out_times(net, F[k], X); TY.append(T[:, 0::2]); TN.append(T[:, 1::2])
    TY = np.stack(TY, 1); TN = np.stack(TN, 1); S = (TN - TY).sum(2); score = (TY < TN).sum(2); cand = score == score.max(1, keepdims=True)
    return dict(tie_low=float((np.where(cand, np.arange(10)[None, :], 99).argmin(1) == y).mean()), margin_sum=float((S.argmax(1) == y).mean()))
if __name__ == '__main__':
    os.makedirs(OD, exist_ok=True)
    todo = [(s, k) for s in seeds for k in range(10) if not os.path.exists(f'{OD}/{TAG}_{s}_{k}.npz')]
    print('todo', len(todo), flush=True)
    with Pool(4) as p:
        for a in p.imap_unordered(job, todo): pass
    done = set(json.loads(l)['seed'] for l in open(OUT8) if json.loads(l)['ordpad'] == int(TAG[1])) if os.path.exists(OUT8) else set()
    def idx(p, off): return np.frombuffer(open(p, 'rb').read(), np.uint8)[off:]
    Xt = idx(M.D + 't10k-images-idx3-ubyte', 16).reshape(-1, 28, 28).astype(np.int64); yt = idx(M.D + 't10k-labels-idx1-ubyte', 8).astype(np.int64)
    XT = 100000 + 400 + np.minimum(np.floor(Xt.reshape(-1, 14, 2, 14, 2).mean((2, 4)) / 16), 15).astype(np.int64).reshape(-1, 196)
    for s in seeds:
        if s in done or not all(os.path.exists(f'{OD}/{TAG}_{s}_{k}.npz') for k in range(10)): continue
        net = make(s); F = [np.load(f'{OD}/{TAG}_{s}_{k}.npz')['d'] for k in range(10)]
        r = dict(c='mV3p_nR', seed=s, ordpad=int(TAG[1]), val=judge(net, F, XA[va], yA[va]), test=judge(net, F, XT, yt))
        open(OUT8, 'a').write(json.dumps(r) + '\n'); print(r, flush=True)
