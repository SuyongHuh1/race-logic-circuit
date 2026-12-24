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

Depth and fan-in raise race accuracy on the long carry chain: S7 goes from 0.80 to 0.97. At 5% data, the remaining gap to the FA baselines is mostly generalization, since race training accuracy on S7 is ≈1.0 (see `notes/S10_log.md`). Wide parity (P8 and above) is not learned by the race nets.

### Whole table (training on all 65,536 rows)

From `tables/full_table_errors.csv`. "Exact" counts seeds with zero wrong rows.

| Task | Race 5L fan-in 12, exact | Race, median errors (range) | Integer FA 4,224, exact | FA, median errors (range) |
|---|---|---|---|---|
| S4 | 3/3 | 0 | 8/10 | 0 (0–24) |
| C8 | 3/3 | 0 | 10/10 | 0 |
| P6 | 3/3 | 0 | 10/10 | 0 |
| MAJ | 0/3 | 188 (169–205) | 10/10 | 0 |
| S6 | 8/10 | 0 (0–6) | 0/10 | 284 (37–895) |
| S7 | 4/10 | 5 (0–37) | 0/10 | 602.5 (291–1,737) |

![Whole-table errors](figures/fig_full_table.png)

**Figure 2.** Wrong rows out of 65,536 after training on the whole table. Each point is one seed and the tick is the median; numbers above the points are seeds with zero errors.

- Race runs 500 epochs, v3.1.
- Integer FA uses the same 4,224 weights, threshold 256 (chosen from the grid in `raw/S11paper/fa_int_full_thrgrid.jsonl`).

On the long carry chain the race net learns the table exactly or nearly exactly, where integer FA of the same size does not. Majority is the race net's weak task (≈0.3% of rows wrong). Wider cells do not close this gap: with fan-in 16 the same net still gets 180, 185 and 202 rows wrong (seeds 101–103; `raw/S11paper/full_table_vm.jsonl`, rows with `FAN=16`), against 169–205 at fan-in 12.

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

## Supplementary and negative results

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
