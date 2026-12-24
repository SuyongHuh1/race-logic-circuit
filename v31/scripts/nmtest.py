"""N-MNIST E1: ONE-TIME official test (10k) of the saved per-class finals from nm8.py. Usage (repo root): python3 nmtest.py <findir> <out.jsonl>"""
import sys, os, json
OD, OUT8 = sys.argv[1], sys.argv[2]; sys.argv = ['nm/nm_run.py', 'E1', '101', '/dev/null']
src = open('nm/nm_run.py').read(); src = src[:src.index("if __name__ == '__main__':")]; exec(compile(src, 'nm/nm_run.py', 'exec'))
te = np.load('./nm/nm_test.npz'); Xt = encode(te); yt = te['y'].astype(np.int64)
for tag in ('o1', 'o0'):
    for s in range(101, 107):
        SEED = s; net = make(); R = [np.load(f'{OD}/{tag}_{s}_{k}.npz')['d'] for k in range(10)]
        r = dict(enc='E1', seed=s, ordpad=int(tag[1]), split='test', ntest=int(len(yt))); r.update(judge([out_times(net, d, Xt) for d in R], yt))
        open(OUT8, 'a').write(json.dumps(r) + '\n'); print(r, flush=True)
