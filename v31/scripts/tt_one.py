"""Run one truth-table group of st2v21 H_base (dev), skipping (g, f) already in out. Env: TLATE, ONLYG, ORDPAD."""
import sys, os, json
out, tl = sys.argv[1], int(sys.argv[2]); g0 = os.environ['ONLYG']
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.argv = ['v3/st2v21.py', 'H_base', out]
src = open('v3/st2v21.py').read(); src = src[:src.index("if __name__ == '__main__':")]
exec(compile(src, 'v3/st2v21.py', 'exec'))
done = set()
if os.path.exists(out):
    for l in open(out): q = json.loads(l); done.add((q['g'], q['f']))
T = tables(seed=int(os.environ.get('TSEED', 20261203)), groups=((3, 1), (4, 1), (4, 2), (5, 1), (5, 2), (6, 1), (6, 2), (7, 1), (7, 2)), base=int(os.environ.get('TBASE', 3000)))
for tk, L, g in (('xor', [24, 24], 'xor'), ('parity3', [24, 24, 24], 'par')):
    X, Y = task(tk); X = np.asarray(X); Y = np.asarray(Y)
    T += [dict(g=g, f=s, seed=s, nin=X.shape[1], nout=Y.shape[1], X=X, Y=Y, L=L) for s in range(int(os.environ.get('S0', 0)), int(os.environ.get('S0', 0)) + 30)]
T = [t for t in T if t['g'] == g0 and (t['g'], t['f']) not in done]
print('todo', len(T), flush=True)
with Pool(4) as p, open(out, 'a') as fo:
    for r in p.imap_unordered(run, T, chunksize=1):
        r.update(TLATE=tl, ordpad=int(os.environ.get('ORDPAD', '0'))); fo.write(json.dumps(r) + '\n'); fo.flush()
