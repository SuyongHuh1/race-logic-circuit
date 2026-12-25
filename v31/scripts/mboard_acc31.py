# v3.1 copy of v3/mboard_acc.py for tags mv31sNNN (seed = tag[5:]); run from the repo root: python3 v31/scripts/mboard_acc31.py <fpga_runs dir> mv31s101 ...
import runpy, sys
src = open('v3/mboard_acc.py').read().replace("seed = int(tag[4:])", "seed = int(tag[5:])")
exec(compile(src, 'v3/mboard_acc.py', 'exec'), {'__name__': '__main__'})
