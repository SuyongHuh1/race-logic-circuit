"""digits dH_base (v3.0 config) with ORDPAD order, seeds 101-115: val and ONE-TIME test (d.te). Resumable per seed.
Usage (repo root): ORDPAD=0|1 python3 dg8.py <out.jsonl>"""
import sys, os, json
OUT8 = sys.argv[1]; sys.argv = ['v3/s3d21.py', 'dH_base', '/dev/null']
src = open('v3/s3d21.py').read(); src = src[:src.index("if __name__ == '__main__':")]; exec(compile(src, 'v3/s3d21.py', 'exec'))
def job2(s):
    net = GoldenNet(64, 10, cfg['L'], fan_in=cfg['fan'], seed=s, n_init=cfg['n_init'], skip=False, disjoint_out='all', out_fan_in=cfg.get('ofan', 12), out_theta=cfg.get('oth', 4))
    X = d.Xg(cfg['g'])
    r = train_fast(copy.deepcopy(net), X[d.tr], onehot(d.y[d.tr]), cfg.get('E', 1000), rmode=cfg['rmode'], order=1, margin=cfg['margin'])
    pv, _ = predict(net, r['final'], X[d.va]); pt, _ = predict(net, r['final'], X[d.te])
    return dict(c='dH_base', seed=s, ordpad=int(os.environ.get('ORDPAD', '0')), val=float((pv == d.y[d.va]).mean()), test=float((pt == d.y[d.te]).mean()),
                ntr=int(len(d.tr)), nva=int(len(d.va)), nte=int(len(d.te)), epochs=r['epochs'])
done = set(json.loads(l)['seed'] for l in open(OUT8)) if os.path.exists(OUT8) else set()
with Pool(4) as p, open(OUT8, "a") as fo:
    for r in p.imap_unordered(job2, [s for s in range(101, 116) if s not in done]): fo.write(json.dumps(r) + '\n'); fo.flush()
