import sys, json, numpy as np
sys.path.insert(0, '.')
for tag in sys.argv[1:]:
    B = f'./fpga_runs/{tag}'
    e = json.load(open(f'fpga_runs/{tag}/expected.json')); L = open(f'{B}/dump.txt').read().split('\n'); ok = 0; ms_tot = 0; out = []
    for k in range(10):
        S = [l for l in L if l.startswith(f'S {k} ')]
        v = int(S[0].split()[2], 16); hits, ep, ncyc, ms = (v >> 8) & 0x1fff, (v >> 21) & 0x7ff, (v >> 33) & 0xffffffff, int(S[0].split()[3])
        D = np.array([int(l.split()[3], 16) & 0xff for l in L if l.startswith(f'D {k} ')])[::-1]
        ex = e['classes'][str(k)]; m = int((D == np.array(ex['final'])).sum()); ok += m == len(D); ms_tot += ncyc / 25e6
        out.append(f'{k}:{m}/{len(D)} ep{ep}/{ex["stop_ep"]} hits{hits}/{ex["hits"]}')
    print(tag, 'classes bit-exact', ok, '/10 | train time (25 MHz) %.1f s |' % ms_tot, ' '.join(out))
