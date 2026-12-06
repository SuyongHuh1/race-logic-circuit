import subprocess, json, sys
tag, seed_in = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
d = f'fpga_runs/{tag}'; m = json.load(open(f'{d}/meta.json'))
from phys_ref import run
r = run(m['task'], *m['layers'], m['seed'], m['epochs'], m, seed_in)
subprocess.run(['iverilog', '-g2012', '-DSIM', f'-DSEED={seed_in}', '-DFRZ=0', '-DNOINIT=0', f'-DNE={m["E"]}', '-o', f'/tmp/{tag}.vvp', f'{d}/phys_top.v', f'{d}/phys_cell.v', 'rtl_phys/tb_phys.v'], check=True)
out = subprocess.run(['vvp', '-n', f'/tmp/{tag}.vvp'], capture_output=True, text=True).stdout
ep = hits = None; D = {}
for l in out.split('\n'):
    p = l.split()
    if p[:1] == ['EP']: ep, hits, cyc = int(p[1]), int(p[3]), int(p[5])
    if p[:1] == ['D']: D[int(p[1])] = int(p[2])
dv = [D[k] for k in range(m['E'])]
print(json.dumps(dict(tag=tag, seed_in=seed_in, rtl_ep=ep, rtl_hits=hits, ref_ep=r['ep'], ref_hits=r['hits'], d_match=sum(a == b for a, b in zip(dv, r['d'])), E=m['E'], cyc=cyc, ms=cyc * 20e-6)))
