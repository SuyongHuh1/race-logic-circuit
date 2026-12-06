import json, sys, os
EPM = int(os.environ.get('EPM', '0x1fff'), 16)
base = sys.argv[1]
for tag in sys.argv[2:]:
    e = json.load(open(f'./fpga_runs/{tag}/expected.json'))
    L = open(os.path.join(base, tag, 'dump.txt')).read().split('\n')
    S = [l.split() for l in L if l.startswith('S ')]
    D = {int(l.split()[1]): l.split()[2] for l in L if l.startswith('D ')}
    runs = []
    for _, r, p in S:
        v = int(p, 16)
        runs.append(dict(cyc=v >> 32, done=(v >> 31) & 1, ep=(v >> 16) & EPM, hits=(v >> 8) & 0xff))
    dvals = [int(D[a], 16) & 0xff for a in range(e['TOT'])]
    mism = sum(int(a != b) for a, b in zip(dvals, e['final']))
    print(f"{tag}: runs={runs}  | expected ep={e['stop_ep']} hits={e['hits']}/{e['N']} | delays {e['TOT']-mism}/{e['TOT']} match")
