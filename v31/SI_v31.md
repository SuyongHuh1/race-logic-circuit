# Supplementary Note: the v3.1 presentation order

This note records what changed between v3.0 and v3.1, why, and the checks behind it. Every number comes from a file in `v31/results/raw/` or `v31/tables/`; the file is named with each result.

## S1. What changed

v3.1 changes only the order in which training rows are shown. v3.0 showed rows in ROM order (`order=1`). v3.1 uses the address that the RTL generator already contained: in epoch *e*, row *j* is `(st + sd·j) & (N − 1)`, where the start `st` and the odd stride `sd` come from the same xorshift state that the board uses (`st = g & (N−1)`, `sd = 2·((g >> 8) & (N/2 − 1)) + 1`). Because the stride is odd and N is a power of two, every row is visited once per epoch. A table whose size is not a power of two is padded cyclically up to the next one (`ORDPAD=1`); every board ROM in the paper is already 2^m rows, so on the boards nothing is padded and only the order changes.

The learning rule, the exact ±1 token, the noise schedule, sleep, margins and every bit width are unchanged. In the simulators the change is three lines, switched on by `ORDPAD=1` (`fasthw_q15.py`, `fasthw_s2.py`, `fasthw_lut.py`); with it unset, v3.0 is reproduced bit for bit. In the RTL it is `ORDER=0` (`gen_p2.py`); in the physical delay-line RTL it is one line of `phys_top.v` (`gen_phys.py`, `PHYS_ORDER=0`). The stride is a fixed, accuracy-blind schedule computed on the substrate from the frame counter, so it adds no host involvement.

## S2. Effect of the order (development and validation splits)

From `results/raw/S8order/` and `notes/S8_log.md`; v3.0 values are the stored v3.0 runs, re-checked bit for bit where noted.

| Task | v3.0 order | v3.1 order | Difference |
| --- | --- | --- | --- |
| Truth tables (330, development) | 330/330 | 330/330 | – |
| Digits, 15 seeds (validation) | 93.72% | 94.04% | +0.32 points (10/15 seeds up) |
| MNIST, 6 seeds (validation, pair vote) | 90.43% | 90.94% | +0.52 points (4/6) |
| N-MNIST E1, 6 seeds (validation, pair vote) | 81.66% | 81.61% | −0.04 points (3/6) |

On the benchmark test splits no paired 95% interval excludes zero (`tables/main_benchmarks_v30_vs_v31.csv`): digits +0.31 (−0.48, +1.10), MNIST +0.38 (−0.09, +0.84), N-MNIST −0.25 (−1.26, +0.75) points. The Paper 1 results therefore hold under either order.

The order matters on deeper logic. On the 8+8-bit suite ([128, 96], late rail 60, 5 seeds), the stride order alone raised S7 by 26.5 points (to 0.800) and MAJ by 7.4 points; on wider networks the gain on S7 was 18.8–25.8 points (`raw/S8order/s2_cloud_512.jsonl`). Rows shown in ROM order arrive in long correlated runs, and the v3.1 order removes them.

Two v3.0 controls shrink under v3.1, which is consistent with that reading (four-task mean, [128, 96], late rail 60): removing sleep costs 1.3 points instead of 6.0, and margin 12 costs 0.7 instead of 5.8. Under the v3.0 order, sleep and the margin were partly compensating for correlated example streams. In the digits ablation (Fig. 2d), sleep and the margin still matter (−2.56 and −2.59 points).

## S3. Late-rail rule, re-checked under v3.1

The rule `TLATE = k × cell layers` was re-selected with the pre-registered procedure of the earlier study (`notes/S8_log.md`, `raw/S8order/tt_ord0*.jsonl`).

| Cell layers | Late rail (mean accuracy over the four logic tasks) |
| --- | --- |
| 3 | 48: 0.952, 60: 0.966, 64: 0.966, 72: 0.963 |
| 4 | 64: 0.976, 80: 0.974, 96: 0.965 |
| 5 | 64: 0.977, 80: 0.974, 100: 0.963, 120: 0.955 |
| 6 | 64: 0.960, 72: 0.961, 96: 0.961, 120: 0.948, 144: 0.937 |

k = 16 and k = 20 tie on the selection score (0.9675; k = 24 gives 0.9612). Each misses one of the two checks: k = 20 lies 1.3 points below the best value at depth 6 (criterion: within 1 point), and k = 16 learns 329 of 330 truth tables (one 7×2 table fails). A fixed late rail of 64 ticks learns 291/330 (7×1: 21/30, 7×2: 0/30), so the late rail must still grow with depth. The paper uses k = 20, which learns 330/330; the sensitivity curve above is given so that the choice can be judged.

## S4. Tree wiring and the axis-permutation control

Tree-local wiring, in which each first-layer cell draws on neighbouring input bits, raised P8 to 0.999 and S7 to 0.97 (`raw/S9tree_fa/`, `notes/S9_log.md`). When the input axes were randomly permuted before wiring (AXPERM), the gain vanished (P6 0.503, P4 0.832). Tree wiring therefore helps when it matches the task's structure and is not a general improvement; the deep-logic results in the main text use random wiring.

## S5. Soft upper bound

To bound what the same wiring can represent, the race network was relaxed to a differentiable model on the identical 1,536-edge wiring and trained with Adam. It reached 0.909 on S7 (`raw/S5depth/soft_128-96.jsonl`), against 0.800 for the race network at the same size and late rail. Part of the remaining S7 gap is therefore capacity at this size and part is the learning rule.

## S6. RTL equivalence under v3.1 (Icarus Verilog 13.0)

The golden model and the generated RTL were compared on every training frame, sleep frames included (`results/raw/S12rerun/rtl/`).

| Check | Frames matched | Control |
| --- | --- | --- |
| XOR truth table | 38 / 38 | sleep-mask mutant: 28 frames differ |
| Parity-3 truth table | 112 / 112 | sleep-mask mutant: 95 frames differ |
| Digits [80, 60], 2 epochs with sleep | 3,061 / 3,061 | sleep-mask mutant: 1,013 frames differ from frame 2,048 |
| Block-RAM ROM path, N = 512 | 2,222 / 2,222 | sleep-mask mutant: 1,195 frames differ |
| Fault build (5 dead cells, then 25 stuck edges, warm restarts) | 0 of 250 delays differ after each phase | – |
| N-MNIST raw-input path, block-RAM ROM, 512 images, one epoch | 512 / 512 | – |
| N-MNIST raw-input path, case-statement ROM, 256 images, one epoch | 256 / 256 | – |
| 11 RTL mutations | – | all 11 detected |

The case-statement ROM (used for 256 rows or fewer) first lacked the one-vs-rest target bit; the generator was fixed before the 256-image check. The detection sensitivity within a 50-frame window was 0.57 (XOR) and 0.82 (parity-3), the same as under v3.0.

Environment strings: truth tables `V3CELL=1 GMAX=1 NMAX=63 NMIN=1 RSHARED=1 ORDER=0 TLATE=60 MARGIN=3 EVM=1 NW=6 CW=7 AW=2 V3SLEEP=1 WAKEK=1 SLEEPK=4 SLEND=50`; digits: the `dH_base` environment of `v3/s3d21.py` plus `V3CELL=1 ORDER=0 MARGIN=6 V3SLEEP=1 WAKEK=1 SLEEPK=5`.

## S7. Board projects under v3.1

The board projects were built by the v3.0 generators with only the tag and the order changed (`scripts/v31_mkboards.py`). Before building them, the same script was run with the v3.0 order and reproduced the stored v3.0 expectations exactly: digits board dv3s1 (all 1,080 delays, 979 hits, stop epoch 999) and all eight truth-table boards (final delays and stop epochs). The physical delay-line projects keep the v3.0 netlists, with the pattern address in `phys_top.v` changed to the stride; because the RTL changed, Quartus places and routes them anew, so the v3.1 placements P1 and P2 are new physical realizations, not the v3.0 ones.
