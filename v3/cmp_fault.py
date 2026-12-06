import json, sys, os
base, tag = sys.argv[1], sys.argv[2]
e = json.load(open(f'./fpga_runs/{tag}/expected.json')); T = e['TOT']
L = open(os.path.join(base, tag, 'dump_fault.txt')).read().split('\n')
def pv(h): v = int(h, 16); return dict(ep=(v >> 19) & 0x1fff, hits=(v >> 8) & 0x7ff)
for fsel, key in ((1, 'dead_phase'), (2, 'stuck_phase')):
    C = [l.split() for l in L if l.startswith(f'C {fsel} ')][0]; F_ = [l.split() for l in L if l.startswith(f'F {fsel} ')][0]
    D = [int(l.split()[3], 16) & 0xff for l in L if l.startswith(f'D {fsel} ')]
    f = e[key]['final']; m = sum(int(D[T - 1 - a] != f[a]) for a in range(T))
    print(key, 'clean', pv(C[2]), 'exp', e['clean']['stop_ep'], e['clean']['hits'], '| fault', pv(F_[2]), 'exp', e[key]['stop_ep'], e[key]['hits'], '| delays', T - m, '/', T, '| ms', C[3], F_[3])
