import json, sys, os, numpy as np
from collections import Counter
base = sys.argv[1]
for tag in sys.argv[2:]:
    e = json.load(open(f'./fpga_runs/{tag}/expected.json'))
    L = open(os.path.join(base, tag, 'dump.txt')).read().split('\n')
    S = [l.split() for l in L if l.startswith('S ')]
    D = [int(l.split()[2], 16) & 0xff for l in L if l.startswith('D ')]
    runs = []
    for s in S:
        v = int(s[2], 16)
        runs.append(dict(ncyc=(v >> 33) & 0xffffffff, done=(v >> 32) & 1, ep=(v >> 19) & 0x1fff, hits=(v >> 8) & 0x7ff, ms=int(s[3])))
    f = e['final']; T = e['TOT']
    rev = [D[T - 1 - a] for a in range(T)] if len(D) >= T else None
    m_rev = sum(int(a != b) for a, b in zip(rev, f)) if rev else None
    m_fwd = sum(int(a != b) for a, b in zip(D, f))
    print(f"{tag}: runs={runs} | expected ep={e['stop_ep']} hits={e['hits']}/{e['N']} | delays reversed {T-m_rev}/{T}, forward {T-m_fwd}/{T}")
