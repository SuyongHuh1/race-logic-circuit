import json, sys, numpy as np
for tag in sys.argv[1:]:
    B = f'./fpga_runs/{tag}'
    e = json.load(open(f'fpga_runs/{tag}/expected.json')); L = open(f'{B}/dump.txt').read().split('\n')
    runs = []
    for l in L:
        if l.startswith('S '):
            v = int(l.split()[2], 16); runs.append(dict(ep=(v >> 19) & 0x1fff, hits=(v >> 8) & 0x7ff, done=(v >> 32) & 1, ncyc=(v >> 33) & 0xffffffff, ms=int(l.split()[3])))
    D = np.array([int(l.split()[2], 16) & 0xff for l in L if l.startswith('D ')]); exp = np.array(e['final'])[::-1]
    print(tag, 'runs', [(r['ep'], r['hits'], r['ncyc']) for r in runs], '| expected', (e['stop_ep'], e['hits']), '| delays', int((D == exp).sum()), '/', len(exp), '| val', round(e['val_acc'], 4))
