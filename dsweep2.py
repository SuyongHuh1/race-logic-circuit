import json, numpy as np
from multiprocessing import Pool
from digits import run
CFG = [([128, 64, 32], 1000), ([128, 128, 64, 32], 1000), ([128, 32, 64, 32], 300), ([128, 32, 64, 32], 1000),
       ([128, 24, 64, 32], 1000), ([256, 24, 128, 32], 1000), ([128, 24, 96, 24, 64, 32], 1000)]
def job(a):
    (L, ep), s = a; return run(L, s, ep)
if __name__ == '__main__':
    jobs = [(c, s) for c in CFG for s in (1, 2, 3)]
    with Pool(2) as p: R = list(p.imap_unordered(job, jobs))
    json.dump(R, open('dsweep2.json', 'w'))
    for L, ep in CFG:
        S = [r for r in R if r['layers'] == L and r['epochs'] == ep]
        print(f"{str(L):28s} ep{ep:5d} edges {S[0]['edges']:5d}  val {np.mean([r['eval_acc'] for r in S]):.1%} (±{np.std([r['eval_acc'] for r in S]):.1%})  train {np.mean([r['train_acc'] for r in S]):.1%}", flush=True)
