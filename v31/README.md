# v3.1: stride presentation order, deeper logic and resource accounting

This folder adds the v3.1 experiments to the Paper 1 code (`main`, tag `v1.0.0`). Nothing in v3.0 changes. Every script runs **from the repository root**.

## What changed from v3.0

v3.1 changes only the order in which training rows are shown:

- **v3.0** shows rows in ROM order (`order=1`).
- **v3.1** uses the order the RTL address generator already uses: `(st + sd·j) & (N−1)`, with a random start `st` and a random odd stride `sd` each epoch (`order=0`). The ROM is padded cyclically to the next power of two so that every row is visited.

The learning rule, tokens, noise, sleep and bit widths are all unchanged. The patch is three lines in each of `fasthw_q15.py` and `fasthw_s2.py`, switched on by the environment variable `ORDPAD=1`. With `ORDPAD` unset, v3.0 is reproduced bit for bit.

## Main benchmarks: v3.0 vs v3.1

From `tables/main_benchmarks_v30_vs_v31.csv`. The difference is in percentage points, with a paired 95% CI over seeds.

| Benchmark | Split | Seeds | v3.0 | v3.1 | Δ (95% CI) |
|---|---|---|---|---|---|
| Digits 8×8 grey | test | 15 | 0.9107 | 0.9137 | +0.31 (−0.48, +1.10) |
| MNIST 14×14, pair vote | test | 6 | 0.8994 | 0.9032 | +0.38 (−0.09, +0.84) |
| N-MNIST E1, pair vote | test | 6 | 0.8121 | 0.8096 | −0.25 (−1.26, +0.75) |
| Truth tables (330) | dev / test | – | 330/330 | 330/330 | – |

No confidence interval excludes zero, so the Paper 1 results hold under v3.1.

## Deeper logic: the 8+8-bit suite

Each task is a function of two 8-bit numbers *a* and *b*, so the full table has 65,536 rows:

- S*k* = bit *k* of *a+b*; the carry chain grows with *k*.
- C8 = carry out.
- CMP = *a*>*b*.
- MAJ = at least 8 of the 16 input bits are 1.
- P*n* = parity of the interleaved bits a0, b0, a1, ….

The split is fixed (seed 20261218): train 3,277 rows (5%), dev 3,277, test 58,982. **Test was evaluated once**, after all choices were fixed (`results/raw/S11paper/logic5_test.jsonl`; the largest |dev−test| gap is 0.016).

Networks:

| Name | Layout | Fan-in | Late rail | Weights |
|---|---|---|---|---|
| race 3L | [128,96] | 6 | 60 | 1,536 |
| race 5L | [128,96,64,48] | 6 | 100 | 2,208 |
| race 5L fan-in 12 | [128,96,64,48] | 12 | 100 | 4,224 |

The late rail follows the rule TLATE = 20 × cell layers.

Test accuracy, mean over 5 seeds (`tables/logic_suite_5pct_test_wide.csv`; min/max in `logic_suite_5pct_test.csv`):

| Task | race 3L | race 5L | race 5L fan-in 12 | integer FA 1,536 | integer FA 4,224 | float FA 1,536 | MLP |
|---|---|---|---|---|---|---|---|
| S4 | 0.941 | 0.962 | 0.991 | 0.999 | 0.984 | 1.000 | 1.000 |
| S7 | 0.799 | 0.945 | 0.965 | 0.980 | 0.964 | 0.986 | 0.996 |
| MAJ | 0.962 | 0.953 | 0.966 | 1.000 | 0.999 | 1.000 | 1.000 |
| P6 | 0.500 | 0.614 | 0.900 | 0.999 | 0.934 | 1.000 | 1.000 |
| P8 | 0.501 | 0.501 | 0.550 | 0.995 | 0.867 | 0.997 | 1.000 |
| P12 | 0.500 | 0.500 | 0.500 | 0.687 | 0.593 | 0.925 | 0.770 |

![Test accuracy against depth](figures/fig_depth.png)

**Figure 1.** Test accuracy (5% training split) against carry-chain length (a, sum bit *k*) and parity width (b, *n*). Points are the mean of 5 seeds and bars the seed min–max.

Deeper and wider race nets learn longer carry chains with the same local rule: S7 goes from 0.80 (3 layers) to 0.97 (5 layers, fan-in 12), and P6 from chance to 0.90. Race training accuracy on S7 is ≈1.0 (see `notes/S10_log.md`).

### Whole table (training on all 65,536 rows)

From `tables/full_table_errors.csv`. "Exact" counts seeds with zero wrong rows.

| Task | Race 5L fan-in 12, exact | Race, median errors (range) | Integer FA 4,224, exact | FA, median errors (range) |
|---|---|---|---|---|
| S4 | 10/10 | 0 | 8/10 | 0 (0–24) |
| C8 | 9/10 | 0 (0–2) | 10/10 | 0 |
| P6 | 10/10 | 0 | 10/10 | 0 |
| MAJ | 0/3 | 188 (169–205) | 10/10 | 0 |
| S6 | 8/10 | 0 (0–6) | 0/10 | 284 (37–895) |
| S7 | 4/10 | 5 (0–37) | 0/10 | 602.5 (291–1,737) |

![Whole-table errors](figures/fig_full_table.png)

**Figure 2.** Wrong rows out of 65,536 after training on the whole table. Each point is one seed and the tick is the median; numbers above the points are seeds with zero errors.

- Race runs 500 epochs, v3.1.
- Integer FA uses the same 4,224 weights, threshold 256 (chosen from the grid in `raw/S11paper/fa_int_full_thrgrid.jsonl`).

Trained on the whole table, the 5-layer race net learns sum bits 4, 6 and 7, the carry and 6-bit parity exactly or to within a few rows, using only local ±1 delay updates. A fan-in-16 variant on MAJ is in `raw/S11paper/full_table_vm.jsonl` (rows with `FAN=16`).

## Resources

Integer FA multiplies, from `tables/fa_int_multiplies.csv`:

| Weights | Forward MACs per frame | Backward MACs per error frame | Update products per error frame |
|---|---|---|---|
| 1,536 | 1,551 | 992 | 1,551 |
| 4,224 | 4,201 | 3,192 | 4,201 |

Race uses **no multiplies**. A frame is one race of θ-th arrivals; an update is a ±1 change to a 7-bit delay.

Delay or weight writes per training frame, from `tables/writes_per_frame.csv`:

| Task | FA 1,536 | FA 4,224 | race 3L | race 5L | race 5L fan-in 12 (4,224) |
|---|---|---|---|---|---|
| S4 | 4.57 | 27.41 | 14.03 | 14.71 | 5.28 |
| S7 | 9.27 | 32.97 | 21.59 | 14.93 | 6.55 |
| MAJ | 0.20 | 0.60 | 7.70 | 5.81 | 2.82 |
| P6 | 10.85 | 89.61 | 32.11 | 40.38 | 32.34 |

At equal size (4,224), race writes about 5× less than integer FA on the sum bits and about 3× less on P6, but more on MAJ. Race needs more frames: the median including sleep frames is about 2.41M for race versus 1.23M for FA.

## Paper 1 results re-run under v3.1

Every simulation result of the Paper 1 main text was re-run with `ORDPAD=1` (raw files in `results/raw/S12rerun/`, summaries in `tables/v31_*.csv`). `fasthw_lut.py` (measured-tap trainer) received the same three-line `ORDPAD` patch. Board and physical delay-line runs are still the v3.0 runs and will be repeated on hardware.

| Item | v3.0 | v3.1 | File |
| --- | --- | --- | --- |
| Digits validation, exact credit (15 seeds) | 93.72% | 94.04% | `k1_d0.jsonl` |
| Credit split 1/θ / all contributors, digits | 44.81% / 41.25% | 43.20% / 37.51% | `k1_d4.jsonl`, `k1_d3.jsonl` |
| Credit split 1/θ / all contributors, MNIST val | 47.52% / 36.24% | 47.47% / 42.07% | `k1_m4.jsonl`, `k1_m3.jsonl` |
| Truth tables solved, exact / split / all (dev, of 330) | 330 / 132 / 115 | 330 / 133 / 115 | `k1_dev*.jsonl` |
| ±4-tick window credit, digits | 94.51% | 93.89% | `x_cr2.jsonl` |
| Ablations, digits | Fig. 2d | `tables/v31_digits_credit_ablations.csv` | `s5v3_r1.jsonl`, `v7_*.jsonl` |
| Certified at δ = 1 / 3 ticks | 83.3% / 35.0% | 83.8% / 35.4% | `x1q.jsonl` |
| 30% dead cells: after injection → after relearning | 18.2% → 91.6% | 15.2% → 89.9% | `s5v3_fault.jsonl` |
| Drift 1 tick/epoch, learning on / frozen | 94.1% / 43.5% | 93.3% / 38.0% | `k2_drift.jsonl` |
| Delay levels 64 / 32 / 16 / 8 (measured taps) | 92.97 / 91.28 / 80.29 / 45.2% | 92.67 / 90.70 / 76.04 / 33.92% | `k2_phys_v31.jsonl` |
| Latch window 0.5 / 1 / 2 / 4 ns, cost in points | – / 0.4 / 1.7 / 6.3 | 0.66 / 3.15 / 3.44 / 5.50 | `k2_phys_v31.jsonl` |
| MNIST scale 6,120 → 69,120 delays (val) | 86.7% → 93.2% | 87.54% → 93.23% | `k3_scale.jsonl` |
| Hardware approximation, truth tables (2,470 runs): integer timing, noise shape, shared noise, RNG, tie policy | 2,470 / 2,470 | 2,470 / 2,470 | `hw3/hw3_{dev,c,n}.jsonl` |
| Hardware approximation, digits: 4-tick time unit / sleep counter 4 bits / 6 bits / real-valued delays (change, points) | −7.42 / −1.83 / −1.12 / +0.54 | −8.86 / −2.00 / −1.47 / +0.20 | `hw3/hw3_dQ4.jsonl`, `hw3/hw3_dv10.jsonl` |
| Hardware approximation, MNIST 2-bit accumulator (val) | 87.90% | 88.57% | `hw3/hw3_m.jsonl` |
| Translation invariance (cut and shifted timing, 3 seeds) | 1,080 / 1,080 delays | 1,080 / 1,080 delays | `hw3/mbv3.out` |

Test accuracy mean ± s.d. under v3.1 (`tables/benchmarks_v31_sd.csv`): digits 91.37 ± 1.28% (15), MNIST 90.32 ± 0.56% (6), N-MNIST 80.96 ± 1.30% (6). Whole-table runs now use 10 seeds on every task (`tables/full_table_errors.csv`): race fan-in 12 is exact on S4 10/10, C8 9/10, P6 10/10, S6 8/10, S7 4/10.

Re-run commands (repository root, `ORDPAD=1` in the environment): the Paper 1 commands listed in the root README for K1, Fig. 2d, Fig. 6 and Fig. 4d,e, with output paths under `v31/results/raw/S12rerun/`.

### RTL under v3.1 (Icarus Verilog 13.0)

The RTL generator already contains the stride address `(st + sd*j) & (N-1)`; v3.1 sets `ORDER=0` (all ROMs here are powers of two, so no padding is needed). Golden model and RTL were compared on every training frame, sleep frames included (`results/raw/S12rerun/rtl/`):

| Check | Frames matched | Mutant control |
| --- | --- | --- |
| XOR truth table (`v3/v3_rtlcheck.py`) | 38 / 38 | sleep-mask mutant: 28 frames differ |
| Parity-3 truth table | 112 / 112 | sleep-mask mutant: 95 frames differ |
| Digits [80, 60], 2 epochs with sleep (`v3/v3_drtl.py`) | 3,061 / 3,061 | sleep-mask mutant: 1,013 frames differ from frame 2,048 |
| Block-RAM path, N = 512 (`v3/v3_memrtl.py`) | 2,222 / 2,222 | sleep-mask mutant: 1,195 frames differ |
| 11 RTL mutations (`scripts/verif_v31.py mut`, `forced`) | – | all 11 detected (T1–T3, C1–C3, C8 in `mut`; C4–C7 in `forced`) |

Environment: truth tables `V3CELL=1 GMAX=1 NMAX=63 NMIN=1 RSHARED=1 ORDER=0 TLATE=60 MARGIN=3 EVM=1 NW=6 CW=7 AW=2 V3SLEEP=1 WAKEK=1 SLEEPK=4 SLEND=50` (`SLEND=0` for the block-RAM check); digits: the `dH_base` environment of `v3/s3d21.py` plus `V3CELL=1 ORDER=0 MARGIN=6 V3SLEEP=1 WAKEK=1 SLEEPK=5 SLEND=0`. Two further checks under v3.1:

| Check | Result |
| --- | --- |
| Fault build (`v3/v3_faultrtl.py`, `race_cell3f`, N = 512, sleep in both phases): clean → 5 dead cells, clean → 25 stuck edges, warm restarts | 0 of 250 delays differ after every phase; epochs and hit counts equal |
| N-MNIST raw-input path, block-RAM ROM (`scripts/nm_rtlcheck31.py 20000000 out.json 512`), seed-101 class-3 net, 512 images, one epoch | 512 / 512 frames bit-identical (1,032 delays each) |
| Same, case-statement ROM after the one-vs-rest fix, 256 images (`scripts/nm_rtlcheck31.py 3000000 out.json 256`) | 256 / 256 frames bit-identical |

Frame k is compared with the simulator trained sequentially on the first k images of the epoch-0 stride sequence (start 58, stride 365 for 512 images, 109 for 256). The case-statement ROM that the generator uses for 256 rows or fewer lacked the one-vs-rest target (it loaded the raw class number instead of `{8{label == ksel}}`); `gen_p2.py` now builds `yrom_ovr` for that path, and the case ROM writes its rows as hex literals. With the fix, the 256-image run (case-statement ROM) is 256 / 256 frames bit-identical (`rtl/nm_rtlcheck31_N256_caseROM_fixed.json`). The earlier 256-image failures (`nm_rtlcheck31_N256_caseROM.json`, `nm_rtlcheck_N256_caseROM_seq_control.json`) also came from the check itself: it was run without the board variables `V3CELL MARGIN V3SLEEP WAKEK SLEEPK`, so the RTL and the simulator were built with different settings. `scripts/nm_rtlcheck31.py` now sets the board environment itself; a 128-image run and a forced block-RAM 256-image run without it fail the same way and are kept as controls (`rtl/nm_rtlcheck31_noenv_*.json`). No board uses the case-statement path for one-vs-rest (the N-MNIST and MNIST boards use 1,024 and 4,096 images on block RAM).

## Supplementary results

- **Presentation order explains the earlier depth failure** (`notes/S8_log.md`). Under v3.0 ROM order, S7 reached 0.535 (3L) and P6 and above stayed at chance (`notes/S5_log.md`). The stride order alone adds 19–27 points on S7 and 3–7 points on MAJ. Under v3.1 the late-rail gain on S1 shrinks from +17 to about +4 points, and the no-sleep and margin-12 controls lose 1.3 and 0.7 points instead of 6.0 and 5.8.
- **Late-rail rule re-check.** In the pre-registered test, k=16 and k=20 tie at 0.9675. k=20 misses criterion B1 by 1.3 points, and k=16 solves 329/330 truth tables. Each value misses one criterion; the fixed value 64 solves 291/330.
- **Tree wiring is task-aligned, not general** (`notes/S9_log.md`). Tree-local wiring raised P8 to 0.999 and S7 to 0.97. With a random axis permutation the gain disappears (P6 0.503, P4 0.832).
- **Soft upper bound.** An Adam-trained relaxation on the same 1,536-edge wiring reaches 0.909 on S7 (`raw/S5depth/soft_128-96.jsonl`).
- **Per-synapse counters and θ.** HM=1/HB=1 and θ=1,2 gave more whole-table errors than the default (`notes/S10_log.md`).
- **Integer FA ≈ float FA.** With 7-bit weights and 8-bit activations, FA keeps float accuracy on S7 (0.979), so the FA baseline is a fair on-device comparison.
- **Note on S1 truth-table epochs.** The stored v3.0 S1 `tt_test_M1` epoch counts for multi-output groups were not reproduced (all 330 tables are still solved both ways); the S1 run environment was not recorded. Both orders were therefore re-run with the same script (`raw/S11paper/tt_test_ord*.jsonl`).

## Reproducing

```bash
# logic suite, 5% split (dev); test evaluation is a separate one-time step
ORDPAD=1 ORD=0 TLATE=100 python3 v31/scripts/logic_arch.py out.jsonl S7,MAJ,P6 101,102,103,104,105 128,96,64,48 500 "ORDPAD=1;FAN=12"
python3 v31/scripts/testeval11.py out.jsonl out_test.jsonl
# whole table
FULL=1 ORD=0 TLATE=100 python3 v31/scripts/logic_arch.py full.jsonl S6,S7 101,102,103 128,96,64,48 500 "ORDPAD=1;FAN=12"
# integer FA (tasks, seeds, thresholds, epochs, out, weights, split)
FULL=1 python3 v31/scripts/fa_int.py S6,S7 101,102,103 256 500 fa.jsonl 4224
# v3.1 main benchmarks
ORDPAD=1 python3 v31/scripts/dg8.py digits.jsonl
ORDPAD=1 python3 v31/scripts/tt.py tt.jsonl
```

`ORD` defaults to 1 (v3.0 order). The delay cache `v31/delays/` is written by the drivers and is not tracked.

## Files

| Path | Contents |
|---|---|
| `scripts/` | Drivers: logic suite (`logic_arch.py`, `arch.py`), test evaluation (`testeval11.py`), benchmarks (`dg8.py`, `mn8.py`, `nm8.py`, `nmtest.py`, `tt.py`, `tt_one.py`), baselines (`fa_int.py`, `baselines_depth.py`, `softub_depth.py`). |
| `results/raw/` | Every jsonl behind the tables, by study: `S5depth` (depth under v3.0), `S8order` (order effect), `S9tree_fa` (tree wiring, integer FA), `S10acc` (accuracy search, whole table), `S11paper` (paper runs), `v30_reference` (v3.0 rows used for comparison). |
| `tables/`, `figures/` | Tables and figures above. |
| `notes/` | Working logs for each study (in Korean). |


## Boards and physical delay lines under v3.1 (2026-12-25)

All board projects were rebuilt with `scripts/v31_mkboards.py` (stride order, ORDER=0) and run on the DE10-Nano. Every learned delay matched the golden model: truth tables 8/8 configurations (2,480 delays), digits 5 boards (5,400), MNIST 3 boards (30,960), N-MNIST 3 boards (30,960), fault-repair board (1,080 after each phase). MNIST validation from board delays: 90.64%, 91.70%, 90.86%. Physical delay lines (new placements): 84/84 learned, 82/84 frozen-robust; relearning after a placement change faster than from scratch (XOR 2.5 vs 15 epochs, parity-3 5 vs 20; p < 10⁻³); heating left frozen accuracy at 100%. Details: `results/raw/S13boards/board_compare.txt`.

Physical fault recovery (pozf1, parity-3 on the physical lines, 10 jitter seeds per fault set): frozen accuracy after injection 4.4, 3.8 and 3.7 of 8 rows (10% dead cells; 10% and 20% stuck edges); continued learning restored all 8 rows for 10/10 seeds in each set (median 20, 27.5 and 25 epochs; 0.32–0.42 ms), and no recovered network changed a decision when frozen. Raw: `results/raw/S13boards/b1f31.txt`; summary `results/b1f_v31_board.json` (`scripts/b1f_an31.py`; its `sim_*` fields are the v3.0 simulation reference).

### Manuscript figures under v3.1

| Figure | File | Made by |
|---|---|---|
| 2 (exact credit) | `figures/fig2_v31.png` | see SI_v31.md |
| 3 (circuit forms on the digits board) | `figures/fig3_v31.png` | `scripts/k2_fig31.py` (data), `scripts/fig347_v31.ipynb` |
| 4 (physical delay lines) | `figures/fig4_v31.png` | `scripts/fig347_v31.ipynb` |
| 7 (accuracy against a parameter-matched MLP) | `figures/fig7_v31.png` | `scripts/fig347_v31.ipynb` |

Figure 1 is a schematic and is unchanged from v3.0.
