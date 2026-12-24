"""S1 (Paper 1 rerun): 8+8-bit logic tasks with the v3.0 rule (MNIST final config mV3p_nR), varying only the input encoding.
Env set by the caller BEFORE import (golden reads it at import): TLATE (late-rail time), TIE (0 fixed priority / 1 random tie during training).
Usage (repo root): python3 v31/scripts/logic_arch.py <out.jsonl> <tasks,comma> <seeds,comma> [L=128,96] [E=500] [extra=key=val;...]
Split: fixed permutation (SPLIT_SEED) of all 65,536 rows: train 3,277 / dev 3,277 / test rest. Test rows are never evaluated here."""
import sys, os, json, copy, hashlib, numpy as np
# fasthw._forward (evaluation) is njit(cache=True) and freezes the global T_LATE at compile time: keep one numba cache per late-rail value
os.environ.setdefault('NUMBA_CACHE_DIR', '/tmp/nbc_TL' + os.environ.get('TLATE', '40'))
sys.path.insert(0, '.'); sys.path.insert(0, 'v31/scripts')
src = open('v3/s3m21.py').read(); src = src[:src.index("cond, seed, outp = sys.argv")]
_g = {'__name__': 'cfg'}; exec(src, _g); BASE = _g['C']['mV3p_nR']
for k, v in BASE['env'].items(): os.environ.setdefault(k, v)
for kv in (sys.argv[6].split(';') if len(sys.argv) > 6 and sys.argv[6] else []):
    k, v = kv.split('='); os.environ[k] = v
from multiprocessing import Pool
from golden import GoldenNet, T_LATE
from fasthw_q15 import train_fast
from race_judge import out_times
SPLIT_SEED = 20261218; NTR = NDEV = 3277; P = 8
A = np.arange(65536) & 255; B = np.arange(65536) >> 8
X = np.concatenate([(A[:, None] >> np.arange(8)) & 1, (B[:, None] >> np.arange(8)) & 1], 1).astype(np.int64)
S = A + B
TASKS = {'CMP': A > B, 'C8': S >= 256, 'MAJ': X.sum(1) >= 8, 'S4': (S >> 4) & 1, 'S7': (S >> 7) & 1,
         'PAR4': (X[:, 0] ^ X[:, 1] ^ X[:, 8] ^ X[:, 9]), 'XOR2': X[:, 0] ^ X[:, 8]}
# depth study (2026-12-24): every sum bit of a+b (carry-chain length k), and parity of n interleaved bits a0,b0,a1,b1,...
for _k in range(8): TASKS[f'S{_k}'] = (S >> _k) & 1
_ord = [i // 2 + 8 * (i % 2) for i in range(16)]
for _n in (2, 3, 4, 6, 8, 12, 16): TASKS[f'P{_n}'] = np.bitwise_xor.reduce(X[:, _ord[:_n]], axis=1)
perm = np.random.default_rng(SPLIT_SEED).permutation(65536); TR = np.sort(perm[:NTR]); DEV = np.sort(perm[NTR:NTR + NDEV])
if os.environ.get('FULL') == '1': TR = np.arange(65536); DEV = np.arange(65536); NTR = NDEV = 65536   # S6b: train and judge on the whole truth table
SPLIT_HASH = hashlib.sha256(np.concatenate([TR, DEV]).tobytes()).hexdigest()[:12]
def h(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()[:12]
CODE = {p: h(p) for p in ('v31/scripts/logic_arch.py', 'golden.py', 'fasthw_q15.py', 'fasthw.py', 'race_judge.py')}
L = [int(v) for v in (sys.argv[4] if len(sys.argv) > 4 else '128,96').split(',')]; E = int(sys.argv[5]) if len(sys.argv) > 5 else 500
def decide(T):
    TY, TN = T[:, 0::2], T[:, 1::2]; votes = (TY < TN).sum(1)
    return (votes > P // 2).astype(int), ((TN - TY).sum(1) > 0).astype(int)
def job(a):
    task, seed = a; y = np.asarray(TASKS[task]).astype(np.int64)
    NI = tuple(int(v) for v in os.environ.get('NINIT', '20,60').split(','))
    ARCH = os.environ.get('ARCH', 'base')
    if ARCH == 'base':
        net = GoldenNet(16, P, L, fan_in=int(os.environ.get('FAN', BASE['fan'])), seed=seed, skip=False, disjoint_out='all', out_fan_in=BASE['ofan'], out_theta=BASE['oth'], n_init=NI)
    else:
        from arch import build
        net = build(ARCH, L, seed, fan=int(os.environ.get('FAN', BASE['fan'])), ofan=BASE['ofan'], oth=BASE['oth'], n_init=NI)
    f = train_fast(copy.deepcopy(net), X[TR], np.tile(y[TR][:, None], (1, P)), E, rmode=BASE['rmode'], order=int(os.environ.get('ORD', '1')), margin=int(os.environ.get('LMARGIN', '6')))
    r = dict(task=task, seed=seed, TLATE=T_LATE, TIE=int(os.environ.get('TIE', 0)), L=L, E=E, edges=int(len(f['final'])),
             extra=sys.argv[6] if len(sys.argv) > 6 else '', arch=os.environ.get('ARCH', 'base'), split=SPLIT_HASH, ntr=NTR, ndev=NDEV, full=os.environ.get('FULL') == '1', order=int(os.environ.get('ORD', '1')), epochs=int(f['epochs']), n_init=list(NI), margin=int(os.environ.get('LMARGIN', '6')), numba_cache=os.environ['NUMBA_CACHE_DIR'], sframes=int(f.get('sleep_frames', 0)))
    for nm, idx in (('train', TR), ('dev', DEV)):
        pv, ms = decide(out_times(net, f['final'], X[idx])); r[nm + '_pv'] = float((pv == y[idx]).mean()); r[nm + '_ms'] = float((ms == y[idx]).mean())
    r['full_errors'] = int((decide(out_times(net, f['final'], X))[0] != y).sum()); r['ok'] = bool(f['ok'])
    r['writes'] = int(np.asarray(f['upd']).sum()); r['clip'] = [int(v) for v in f['clip']]; r['tok_frames'] = int(f['tok_frames']); r['sleep_frames'] = int(f.get('sleep_frames', 0)); r['ncells'] = int(net.n_cells)
    r['code'] = CODE
    os.makedirs('v31/delays', exist_ok=True)
    tag = ('o0' if os.environ.get('ORD', '1') == '0' else '') + ('F' if os.environ.get('FULL') == '1' else '') + os.environ.get('ARCH', 'base') + f"_{task}_L{'-'.join(map(str, L))}_TL{T_LATE}_TIE{r['TIE']}" + ('' if NI == (20, 60) else f'_NI{NI[0]}-{NI[1]}') + f"_s{seed}" + (('_' + r['extra'].replace(';', '_').replace('=', '')) if r['extra'] else '')
    np.save(f'v31/delays/{tag}.npy', np.asarray(f['final'], np.int16)); r['delays'] = tag
    return r
if __name__ == '__main__':
    out, tasks, seeds = sys.argv[1], sys.argv[2].split(','), [int(s) for s in sys.argv[3].split(',')]
    done = set()
    if os.path.exists(out):
        for l in open(out):
            q = json.loads(l)
            if q['TLATE'] == T_LATE and q.get('arch', 'base') == os.environ.get('ARCH', 'base') and q['L'] == L and q['E'] == E and q.get('order', 1) == int(os.environ.get('ORD', '1')) and q.get('full', False) == (os.environ.get('FULL') == '1') and q['extra'] == (sys.argv[6] if len(sys.argv) > 6 else ''): done.add((q['task'], q['seed']))
    todo = [(t, s) for t in tasks for s in seeds if (t, s) not in done]
    print('todo', len(todo), flush=True)
    with Pool(int(os.environ.get('NPROC', 4))) as p, open(out, 'a') as fo:
        for r in p.imap_unordered(job, todo, chunksize=1):
            fo.write(json.dumps(r) + '\n'); fo.flush(); print(r['task'], r['seed'], r['TLATE'], r['TIE'], round(r['dev_pv'], 4), flush=True)
