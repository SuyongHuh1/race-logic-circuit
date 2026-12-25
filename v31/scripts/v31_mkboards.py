"""v3.1 board projects (stride order ORDER=0; every board ROM is already 2^m rows, so ORDPAD pads nothing and only fixes the order).
Runs the v3.0 generators unchanged except for the tag names (v3 -> v31) and, where they read precomputed expectations, the file name.
Usage (repo root): python3 v31/scripts/v31_mkboards.py <kind> [args]
  kind: tt | ttcheck | d <seeds..> | f | m <seed> | nmsim <seed> | nm <seed> | dcheck <seed>
  dcheck = v3.0 env with ORDER=1 and no ORDPAD: must reproduce fpga_runs/dv3s<seed>/expected.json exactly (checks the env)."""
import os, sys, runpy, multiprocessing
multiprocessing.set_start_method('fork', force=True)   # Python >= 3.14 defaults to forkserver, which re-runs the generator file with the wrapper's argv
kind, args = sys.argv[1], sys.argv[2:]
V31 = dict(ORDER='0', ORDPAD='1')
TT = dict(V3CELL='1', GMAX='1', NMAX='63', NMIN='1', RSHARED='1', TLATE='60', MARGIN='3', EVM='1',
          NW='6', CW='7', AW='2', V3SLEEP='1', WAKEK='1', SLEEPK='4', SLEND='50',
          SIG0='2', SIG1='0.5', KSUB='1', KCAP='1', THETA='3')   # v3.0 truth-table board env (ttcheck reproduces all 8 v3.0 boards)
MB = dict(SIG0='8', SIG1='0.5', GMAX='3', THETA='3', NMAX='127', NMIN='2', EVM='2', KSUB='0', KCAP='99', ACCW='0', TOKMODE='4', TOKK='1',
          TOKMIN='1', TSTALL='0', ROT='0', SLEEP='3', KS='5', SLEND='50', V3CELL='1', MARGIN='6', V3SLEEP='1', WAKEK='1', SLEEPK='5')   # = v3/mboards.sh
def dh_base_env():
    src = open('v3/s3d21.py').read().split("cond, out = sys.argv[1]")[0]
    g = {'__name__': 's3d21_cfg'}; exec(compile(src, 'v3/s3d21.py', 'exec'), g)
    return dict(g['C']['dH_base']['env'], V3CELL='1', MARGIN='6', V3SLEEP='1', WAKEK='1', SLEEPK='5')
def run(path, repl, argv, env):
    os.environ.update(env)
    src = open(path).read()
    for a, b in repl:
        assert a in src, (path, a); src = src.replace(a, b)
    sys.argv = [path] + list(argv)
    g = sys.modules['__main__'].__dict__; g['__file__'] = path   # run in __main__ so multiprocessing can pickle the generators' worker functions
    exec(compile(src, path, 'exec'), g)
sys.path.insert(0, '.')
if kind == 'tt':
    run('v3/v3s_boards.py', [("v3s'", "v31s'"), ("'v3s_5x1_f0'", "'v31s_5x1_f0'"), ('tags_v3s.txt', 'tags_v31s.txt')], [], dict(TT, **V31))
elif kind == 'ttcheck':   # v3.0 order: must reproduce fpga_runs/*v3s/expected.json
    run('v3/v3s_boards.py', [("v3s'", "chk'"), ("'v3s_5x1_f0'", "'chk_5x1_f0'"), ('tags_v3s.txt', 'tags_chk.txt')], [], dict(TT, ORDER='1'))
elif kind in ('d', 'dcheck'):
    env = dh_base_env()
    if kind == 'd': env.update(V31); repl = [("tag = f'dv3s{seed}'", "tag = f'dv31s{seed}'")]
    else: env['ORDER'] = '1'; os.environ.pop('ORDPAD', None); repl = [("tag = f'dv3s{seed}'", "tag = f'dchk{seed}'")]
    run('v3/v3_dboards.py', repl, args, env)
elif kind == 'f':
    run('v3/v3_fboard.py', [("tag = 'dv3f1'", "tag = 'dv31f1'")], [], dict(dh_base_env(), **V31))
elif kind == 'm':
    run('v3/v3_mboards.py', [("tag = f'mv3s{seed}'", "tag = f'mv31s{seed}'")], [args[0], 'all'], dict(MB, **V31))
elif kind == 'nmsim':
    run('nm/nm_board.py', [], ['sim', args[0], '1024', f'nm/nb_{args[0]}_ne31.npz'], dict(MB, **V31))
elif kind == 'nm':
    run('nm/nm_mkboard.py', [("tag = f'nmv3s{SEED}'", "tag = f'nmv31s{SEED}'"), ("f'nm/nb_{SEED}_ne.npz'", "f'nm/nb_{SEED}_ne31.npz'")], [args[0]], dict(MB, NE_T='1024', **V31))
