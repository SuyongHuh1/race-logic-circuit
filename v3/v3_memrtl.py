"""v3.0 RTL check of the block-RAM (MEM, N>256) path with sleep: random 9-input truth table (N=512), net [24,24], 3 epochs, SLEND=0; every frame vs golden."""
import sys, json, numpy as np
sys.path.insert(0, '.')
import gen_p2
rng = np.random.default_rng(5); X = 100000 + 4 * 100 + rng.integers(0, 16, (512, 8)); Y = rng.integers(0, 2, (512, 1))
kw = dict(cell='rtl/race_cell3.v', netkw=dict(skip=False, disjoint_out=True, fan_in=5), n_init=(10, 30), XY=(X, Y), maxcyc=30_000_000)
for name, mut in (('v3.0', None), ('mutant sleep mask', lambda t: t.replace("mask <= sl ? 5'd15", "mask <= sl ? 5'd7"))):
    r = gen_p2.run('xor', [24, 24], (3,), 3, 3, 'v3mem' + ('m' if mut else ''), mutate=mut, **kw)
    print(json.dumps(dict(rtl=name, frames=r['rtl_train_frames'], golden=r['golden_train_frames'], bad=r['frames_with_any_delay_mismatch'], first_bad=r['first_bad_frame'], evals_equal=r['evals_equal'])), flush=True)
