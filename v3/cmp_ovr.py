import json, sys, os
base = sys.argv[1]
for tag in sys.argv[2:]:
    e = json.load(open(f'./fpga_runs/{tag}/expected.json')); T = e['TOT']
    L = open(os.path.join(base, tag, 'dump.txt')).read().split('\n')
    tot_ok = 0; rows = []
    for k in range(10):
        ex = e['classes'][str(k)]
        S = [l.split() for l in L if l.startswith(f'S {k} ')]
        D = [int(l.split()[3], 16) & 0xff for l in L if l.startswith(f'D {k} ')]
        v = int(S[0][2], 16); ep = (v >> 21) & 0x7ff; hits = (v >> 8) & 0x1fff; ms = int(S[0][3])
        f = ex['final']; m = sum(int(D[T - 1 - a] != f[a]) for a in range(T)) if len(D) >= T else T
        tot_ok += T - m; rows.append((k, ep, ex['stop_ep'] % 2048, hits, ex['hits'], T - m, ms))
    print(tag, 'delays', tot_ok, '/', 10 * T)
    for r in rows: print('  class %d ep %d/%d hits %d/%d delays %d ms %d' % r)
