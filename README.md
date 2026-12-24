# Race-logic circuits that compute their own exact subgradients

Code, RTL and result files for the paper *Race-logic circuits that compute their own exact subgradients: in-substrate delay learning on FPGA boards and uncalibrated delay lines* (arXiv, 2026) and its Supplementary Information. Archived release: [doi:10.5281/zenodo.24900053](https://doi.org/10.5281/zenodo.24900053).

The main model is **v3.0**: a θ-th-arrival race cell, a causal latch (a 4-bit cause index per cell in the digital RTL, one flag per input in the physical cell), ±1 tokens along the causal path, 1-LSB awake jitter, proportional sleep (label replay), last 50 epochs awake, 7-bit delays. **v1.5** is the reference rule used for comparison.

> **v3.1 branch.** The `v31/` folder adds the stride-order (v3.1) rerun, the 8+8-bit depth suite, whole-table runs, integer feedback-alignment baselines and resource counts. See [`v31/README.md`](v31/README.md).

## Layout

| Path | Contents |
|---|---|
| `golden.py`, `fasthw*.py`, `racesim.py` | Network builder and golden (bit-exact) training models. `fasthw_q15.py` is the image/digits model, `fasthw_s2.py` the truth-table model, `fasthw_lut.py` the measured-tap model. |
| `dgray.py`, `digits.py`, `mnist_size.py` | Data encoders (digits 8×8 grey, MNIST 14×14 4-bit). |
| `gen_p2.py`, `gen_fpga*.py`, `gen_phys.py`, `rtl/`, `rtl_phys/`, `fpga/` | RTL generators, hand-written cells (`race_cell3*.v`, `phys_cell.v`), DE10-Nano Quartus templates. |
| `v3/` | All v3.0-era experiment drivers, analysis scripts and their result files (`*.jsonl`, `*.json`). |
| `nm/` | N-MNIST parser, runner and baselines. |
| `theory/` | Numerical checks of the theorems in SI §S1. |
| `meth/`, `meth2/`, `meth_check*.py` | Stop-rule study (SI §S7). |
| `fpga_runs/` | Per-run board artifacts for the reported boards: generated top, `expected.json`, Quartus settings, input ROMs, and the board scan `dump.txt`; JTAG Tcl and Windows batch runners. |
| `v2/` | Earlier development scripts quoted in SI §S2 (v1.2, v1.3). |

All scripts are run **from the repository root** (`python3 v3/x1q.py …`, `bash v3/k1.sh`). Paths inside scripts are relative to the root.

## Setup

```bash
pip install -r requirements.txt
# MNIST (idx files) for MNIST experiments
mkdir -p data/mnist && cd data/mnist && \
  for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do \
    curl -O https://storage.googleapis.com/cvdf-datasets/mnist/$f.gz && gunzip $f.gz; done; cd ../..
# (mirror if the URL above is blocked: https://github.com/fgnt/mnist; check the files against the official MD5 sums)
export MNIST_DIR=./data/mnist/   # official files. mnist_size.py rotates the training file by 5,000 images (see below)
# N-MNIST: download the official Train.zip / Test.zip, unpack to data/N_MNIST/, then
python3 nm/parse.py            # writes nm/nm_train.npz, nm/nm_test.npz
```
**MNIST split.** All experiments used the official training file rotated by 5,000 images (`mnist_size.ROT`): row *i* is official image (*i* + 5000) mod 60000. "Validation 50,000–59,999" is therefore official training images 55,000–59,999 and 0–4,999, and training images come from 5,000–54,999. Test values use the official `t10k` file. An earlier working copy of `t10k` held 77 duplicated images; the values computed on it are kept as `v3/test_v3_dupcopy.json`, `r2_results_dupcopy.json`, `s4nn_mnist_dupcopy.out` (SI, “MNIST data files”).

Digits (8×8) come from `sklearn.datasets.load_digits`. RTL checks need Icarus Verilog 12; board builds need Quartus Prime Lite 20.1 and a DE10-Nano (5CSEBA6U23I7).

Tested with Python 3.13, numpy 2.5, scipy 1.18, scikit-learn 1.9, numba 0.68.

## Where each result comes from

Validation/development numbers unless marked *test*. Each test set was evaluated once per model specification (before v3.0 was designed, the digits and MNIST test sets were also evaluated once each for two earlier specifications; see Methods).

### Main text

| Paper item | Script(s) | Result file(s) |
|---|---|---|
| Theorem 1 on the v3.0 networks | `theory/t1_v3_check.py` | `theory/t1_v3_check.out`, `.json` |
| Mean token = smoothed gradient (Fig. 2a) | `theory/a3_check.py`, `theory/lib.py` | `theory/a3_check.out`, `theory/a3_rows.json` |
| Exact vs heuristic credit (Fig. 2b,c; K1) | `v3/k1.sh`, `v3/k1b.sh`, `v3/k1m.sh` (env `CRED=0/3/4/5` in `fasthw_q15.py`, `fasthw_s2.py`) | `v3/k1_*.jsonl` |
| CMA-ES / SPSA (Fig. 2b; B6) | `v3/k2_b6.py`, `v3/k2_rest.sh` | `v3/k2_b6.jsonl`, `v3/k2_b6grid.jsonl` |
| Ablations (Fig. 2d) | `v3/s5v3.py r1` via `v3/s5v3.sh`; no sleep: `v3/s3d21.py dH_noS` (`v3/v7.sh`) | `v3/s5v3_r1.jsonl`, `v3/v7_dH_noS.jsonl` |
| Final configurations | `v3/s3d21.py` (digits `dH_base`, v1.5 `dfin`), `v3/s3m21.py` (MNIST `mV3p_nR`), `v3/st2v21.py` (truth tables `H_base`) | digits `dH_base`: `v3/hw3_d.jsonl`, `v3/k1_d0.jsonl` (bit-identical to the `dV3p_nR` rows of `v3/s3d21.jsonl`); `v3/s3m21.jsonl`, `v3/st2v21*.jsonl` |
| Hardware approximations, unified accumulator width | `v3/hw3.sh`, `v3/hw3b.sh`; MNIST `mH_acc2` in `v3/s3m21.py` | `v3/hw3_*.jsonl`, `v3/s3m21.jsonl` (`mH_acc2` vs `mV3p_nR`) |
| Accumulator / sleep bit widths (R13) | `v3/k2_r13.py`, `v3/k2_r13.sh` | `v3/k2_r13.jsonl` |
| Hidden low-order bits (K3a) | `v3/k3_hb.py`, `v3/k3_m.py`, `v3/k3.sh`, `v3/k3b.sh` | `v3/k3_hb.jsonl`, `v3/k3_hbm.jsonl` |
| Truth-table boards (2,480/2,480) | `v3/v3s_boards.py` (projects), `fpga_runs/run_st6v3_t.bat`, `cmp_dump.py` | `fpga_runs/{xor*,parity3*}v3s/`, `fpga_runs/v3s_5x1_f0/` |
| Digits boards (5,400/5,400) | `v3/v3_dboards.py`, `fpga_runs/run_st6v3_d.bat`, `v3/cmp_scan.py` | `fpga_runs/dv3s1..5/dump.txt` |
| MNIST boards (30,960/30,960), board accuracy | `v3/v3_mboards.py`, `v3/mboards.sh`, `fpga_runs/run_st6v3_m.bat`, `v3/cmp_ovr.py`, `v3/mboard_acc.py` | `fpga_runs/mv3s101..103/dump.txt` |
| RTL vs golden, every frame | `v3/v3_rtlcheck.py`, `v3/v3_drtl.py`, `v3/v3_memrtl.py`, `v3/v3_faultrtl.py` | `v3/v3_rtlcheck.json`, `v3/*rtl*.log` |
| v3.0 RTL mutation controls, fire/cause sensitivity (SI) | `v3/verif_v3.py` (`mut`, `forced`, `sens`) | `v3/verif_v3_mut.jsonl`, `v3/verif_v3_forced.jsonl`, `v3/verif_v3_sens.json` |
| Judge RTL 10,000/10,000 per v3.0 board | `r3_judge_v3.py` (v3.0 boards; `r3_judge.py` is the earlier v1.x check) | `v3/r3_judge_v3.jsonl` |
| Fig. 3 (circuit forms on board dv3s1) | `v3/k2_fig.py` | `r6_data_v3.json`, `r6b_v3.json` |
| One-shot tests (truth tables 330/330) | `v3/test30.sh` | `v3/test30.jsonl` |
| One-shot tests (Fig. 5a; digits, MNIST; MNIST re-evaluated on the official test file, V8) | `v3/test_v3.py`, `v3/s7_mfinals.py`, `v3/v8.sh` | `v3/test_v3.json` (faulty-copy values: `v3/test_v3_dupcopy.json`) |
| Parameter-matched baselines (Table 2) | `r2_baselines.py`, `r10_diag.py`, `v3/test_v3.py` | `r2_results.json` (faulty-copy values: `r2_results_dupcopy.json`), `r10_diag.json`, `v3/test_v3.json` |
| Scale curve and MLP (Fig. 5b) | `v3/k3_m.py`, `v3/k3c.sh`, `v3/k3_mlp.py` | `v3/k3_scale.jsonl`, `v3/k3_mlp.jsonl` |
| Ensembles, H4, large-system Jaccard (SI) | `v3/ext.py`, `v3/ext_mlp2.py`, `v3/h4.sh`, `v3/h4_an.py`, `v3/ext_ens_an.py`, `v3/s5_r10m_v3.py` (v3.0 boards, pair-vote and margin-sum decisions; `v3/s5_r10m.py` is the v1.x version) | `v3/h4_rows.json`, `v3/ext.out`, `v3/s5_r10m_v3.json` |
| N-MNIST v1.5 reference (V9) | `nm/v9.sh` (`NM_VER=v15 nm/nm_run.py`), `nm/v9_an.py` | `nm/v15_test.jsonl`, `nm/v9_an.json` |
| N-MNIST and complementary rail | `nm/parse.py`, `nm/nm_run.py`, `nm/nm_mlp.py`, `nm/val.sh`, `nm/final.sh`, `nm/e4.sh`, `nm/nm_stats.py` (input statistics, unfired first-layer cells) | `nm/val.jsonl`, `nm/test.jsonl` (rows carry validation and `test_*` values), `nm/mlp_*.jsonl`, `nm/nm_stats.json` |
| Certified robustness (Fig. 6a) | `v3/x1q.py`, `v3/x1q.sh` | `v3/x1q.jsonl` |
| Faults and one-shot drift (Fig. 6b) | `v3/s5v3.py fault` | `v3/s5v3_fault.jsonl` |
| Fault-recovery board | `v3/v3_fboard.py`, `v3/cmp_fault.py` | `fpga_runs/dv3f1/` (`dump_fault.txt`) |
| Continuous drift (Fig. 6c) | `v3/k2_drift.py` | `v3/k2_drift.jsonl` |
| Delay-line characterisation (Fig. 4a) | `dl_an.py`, `fpga_runs/run_dl.tcl` | `dl_taps.npy`, `fpga_runs/dl1/` |
| Latch decision width | `b0_an.py`, `fpga_runs/run_b0.tcl` | `b0_res.json`, `fpga_runs/b0/` |
| N-MNIST boards (30,960/30,960; V10) | `nm/nm_board.py` (simulator, `NE_T=0/1024`), `nm/nm_mkboard.py` (projects; raw-input path in `gen_p2.py`), `nm/nm_rtlcheck.py` + `nm/nm_rtlcmp.py` (Icarus, first 37 frames), `fpga_runs/run_nmv3.bat`, `run_nmv3b.bat` + `run_ovr_resume.tcl` (resume after a JTAG drop), `v3/cmp_ovr.py` | `nm/nb_*.npz`, `nm/nm_rtlcmp.out`, `fpga_runs/nmv3s101..103/dump.txt`, `nm/nmboard_cmp.txt` |
| Truth-table parameter-matched MLP (Table 1; V10) | `v3/ttmlp.py` (dev grid, then test once) | `v3/ttmlp_dev.jsonl`, `v3/ttmlp_test.jsonl` |
| Filled table cells (V10): certification δ=5/6, hardware rows (digits Q4, saturation 4/6, real-valued delays `RRES=16`; truth-table KS 3/4, saturation 8/10, accumulator 1/4), MNIST PA credit | `v3/v10.sh` (`v3/x1a.py`, `v3/s3d21.py`, `v3/v10_t.sh`, `v3/v10_m3.sh`), gate for the new `RRES`/`NE_T` code paths: `v3/v10_gate.py` | `v3/x1a.jsonl`, `v3/v10_hw_*.jsonl`, `v3/k1_m3.jsonl`, `v3/v10_gate.out` |
| Physical learning B1-N (v3.0) | `gen_phys.py`, `phys_ref.py`, `fpga_runs/run_b1nv3.tcl`, `v3/b1nv3_an.py` | `fpga_runs/b1nv3.txt`, `v3/b1nv3.json` |
| Physical v3.0 board, 84/84 | `fpga_runs/run_pv3.tcl`, `v3/pv3_an.py` | `fpga_runs/pv3_ph{p,x}.txt`, `v3/pv3_res.json` |
| Physical faults B1-F | `v3/b1f_setup.py`, `v3/b1f_simcheck.py`, `v3/b1f_an.py`, `fpga_runs/run_b1f.tcl` | `fpga_runs/b1f.txt`, `v3/b1f_*.json` |
| Heat B1-H (Fig. 4c) | `fpga_runs/run_b1h2.tcl`, `run_b1hl3.tcl`, `v3/b1h_an.py`, `v3/b1hl_an.py`; ambient run phh1 and heater ALMs: `v3/pc_evidence/pc_evidence.py` | `v3/b1h_phh2.json`, `v3/b1hl_phl3.json`, `v3/pc_evidence/pc_evidence.json` |
| Placement transfer (v3.0 physical; Fig. 4b) | `fpga_runs/run_pv3.tcl`, `v3/pv3_an.py` | `v3/pv3_res.json`, `v3/pv3_res_v5.txt` |
| Translation invariance | `v3/mbv3.py` | `v3/mbv3.json` |
| Cable delay / multi-board simulation | `v3/b2s.py`, `v3/b3s.py` | `v3/b2s*.jsonl`, `v3/b3s.jsonl` |
| Device levels, latch window (Fig. 4d,e) | `v3/k2_phys.py`, `v3/k2_phys.sh` | `v3/k2_phys.jsonl` |
| Measured taps, local wiring | `v3/s5v3.py x3`, `v3/s5v3.py loc` | `v3/s5v3_x3.jsonl`, `v3/s5v3_loc.jsonl` |
| Resources and timing (Methods), ALM per physical edge, digits board utilisation | Quartus Prime Lite 20.1 fit/timing reports collected from the lab PC; `v3/pc_evidence/pc_evidence.py` | `v3/pc_evidence/quartus/*/`, `v3/pc_evidence/pc_evidence.json` |
| v1.5 boards: XOR seeds 3, 4 not solved; B1-N v1.5 87/100, XOR 107 µs | `v3/pc_evidence/check_v15_xor.py`, `v3/pc_evidence/b1n15_an.py` | `v3/pc_evidence/xor*v15/`, `v3/pc_evidence/v15_xor_board.json`, `v3/b1n15.json` |
| Label-free sleep, no sleep (R2, SI ablations) | `v3/v7.sh` (`dH_LF`, `dH_noS` in `v3/s3d21.py`; `mH_LF` in `v3/s3m21.py`), `v3/v7_an.py` | `v3/v7_*.jsonl`, `v3/v7_an.json` |

### Supplementary Information

| SI section | Script(s) | Result file(s) |
|---|---|---|
| §S1 participation bound and structural block; decision-list mistake bound and its conjunction corollary (with `adv` for advance tokens) | `theory/r9_check.py`, `theory/r8_check.py` | `theory/r9_check.json`, `theory/r8_ltd.json`, `theory/r8_adv.json` |
| §S1.8 certification, input-timing ε, attack, margin 6 vs 0 | `v3/x1q.py`, `v3/x1v.py` | `v3/x1q.jsonl`, `v3/x1v_*.jsonl` |
| §S2 milestones v1.1–v1.3 | `p25.py`, `v12test.py`, `v13test.py` | `p25_results.json`, `v12test.json`, `v13test.json` (original runs, 11-29). `v2/v12test.json`, `v2/v13test.json` are a 12-01 re-run of the same scripts after shared simulator modules changed (215/240, 234/240); the SI quotes the original runs. |
| §S2 training cost v3.0 vs v1.5 | `v3/epoch_cost.py` | `v3/epoch_cost.json` |
| §S3 hardware approximations | `v3/hw3.sh`, `v3/st2v21.py`, `v3/s3d21.py` | `v3/hw3_*.jsonl` |
| §S4 RTL verification: mutation controls, fire/cause sensitivity, boundary bug, decision circuit | `v3/verif_v3.py`, `r3_judge_v3.py`, `v3/v3_memrtl.py` | `v3/verif_v3_*.json*`, `v3/r3_judge_v3.jsonl`, `v3/v3_memrtl_fix2.log` |
| §S5 other settings (E3–E6) | `v3/ext.py` | `v3/ext_d.jsonl`, `v3/ext.out` |
| §S6 credit, derivative-free | see K1, B6 above; CRED=5 bit-identity `v3/k1_cred5.py`; SPSA loss trace `v3/spsa_loss.py` | `v3/k1_cred5.json`, `v3/spsa_loss.json` |
| §S7 stop rules (v3.0) | `v3/meth_v3.py` | `v3/meth_v3.jsonl` (earlier v1.x study: `meth_check2.py`, `meth2/`) |
| §S8 faults table, drift | `v3/s5v3.py`, `v3/k2_drift.py` | `v3/s5v3_fault.jsonl`, `v3/k2_drift.jsonl` |
| §S9 diversity, H4, configuration E, scale | `v3/ext_ens_an.py`, `v3/h4_an.py`, `v3/cfgE_check.py` (v3.0 configuration E; `u_ens.py` is the v1.x study), `v3/k3_*` | `v3/h4_rows.json`, `v3/cfgE_check.json`, `v3/k3_*.jsonl` |
| §S10 N-MNIST encodings, input statistics | `nm/nm_run.py`, `nm/nm_stats.py` | `nm/val.jsonl`, `nm/nm_stats.json` |
| §S11 ten-class physical systems, mapping, physical faults (B1-F) | `v3/r3s.py`, `v3/r3s_an.py`, `v3/k3_map.py` | `v3/r3s.jsonl`, `v3/r3s_an.json`, `v3/k3_map.json` |
| §S12 reimplementation of Mirsadeghi et al. | `mirsa2.py`, `mirsa_eval.py` (configurations in `mirsa_best_cfgs.json`), `s4nn_mnist.py 60` | `mirsa_eval.jsonl`, `mirsa_eval_summary.json`, `s4nn_mnist.out` |

## Provenance

Results produced from 2026-12-06 on carry a `<result>.prov.json` written by `tools/prov.py`: command, time, environment variables and the SHA-256 of every local module and RTL file used. Earlier result files have no such record. `python3 tools/check_prov.py` checks the records: scripts whose absolute paths were rewritten when this repository was assembled are listed in `tools/prov_repo_map.json` with their original and repository hashes. `tree`-type records hash the whole working tree at run time, so files edited later (for example a figure script) show as different even when unrelated to that result. Two earlier files were re-generated with provenance and came out bit-identical: `v3/x1q.jsonl` (rows `dH_base`, `dfin`; re-run `v3/x1q_rerun.jsonl`) and `r6_data_v3.json`. `v3/verif_v3_sens.json` was re-run with the final `v3/verif_v3.py` (same values; the first run is kept as `v3/verif_v3_sens_old.json`). `theory/r8_ltd.json` and `theory/r8_adv.json` were rewritten on 12-06 at 12:24 after a path fix in `theory/r8_check.py` (same values). The follow-up runs are listed in `v3/v7.sh`, `v3/q2.sh` and `v3/v8.sh`. Known differences reported by `tools/check_prov.py`: `gen_p2.py` changed on 12-06 after the `verif_v3_*` and `x1v_*` runs (the testbench now reads the evaluation hit counter at the design width; this only matters for tables with more than 255 patterns, see `v3/v3_memrtl2.sh`), and `s4nn_mnist_dupcopy.out` is an archived result from the earlier data path. On 12-06 evening (V10) two gated code paths were added: `RRES` (real-valued delays) and `NE_T` (no-event time for raw N-MNIST input) in `fasthw_q15.py`, and the raw-input ROM in `gen_p2.py`; with both unset the code is unchanged, which `v3/v10_gate.py` confirmed by re-running digits `dH_base`/`dfin` (15/15 seeds) and MNIST `mV3p_nR` seed 101 bit-identically (`v3/v10_gate.out`). Records written before that edit therefore list `fasthw_q15.py` or `gen_p2.py` as changed, and records written before the `NM_VER` option list `tools/prov.py`. The records of `v3/v7_dH_LF.jsonl` and `v3/v7_dH_noS.jsonl` list `v3/s3d21.py` as changed for the same reason: the V10 configurations `dH_Q4`, `dH_scap*` and `dH_real` and the `RRES` scaling of the margin threshold were added afterwards (unchanged with `RRES` unset). On 12-07 (V11) six result files were re-run from `v3/v11.sh`, each under its own record, and compared row by row with the files they replaced, which are kept in `v3/v11_prev/` (`v3/v11_cmp.py`, output `v3/v11_cmp.txt`): `r2_results.json`, `v3/v10_gate_m.jsonl`, `v3/v10_gate_d.jsonl` (`v3/v10_gd.sh`), `v3/v10_hw_d.jsonl` (`v3/v10_d.sh`, all four digits conditions under one record) and `v3/v10_hw_c.jsonl`, `v3/v10_hw_n.jsonl` (`v3/v10_t_c.sh`, `v3/v10_t_n.sh`). The V10 run had written the three truth-table files from one wrapper and copied its record; those copies are replaced. `tools/prov.py` now also records `RRES`, `NE_T` and `SCAP`. `nm/nm_board.py` and `v3/x1a.py` set `sys.argv` themselves, so their records do not show the no-event time; the file names do (`nb_101_inf.npz`: no-event rails never fire; `nb_*_ne.npz`: they fire at 1,024 ticks). `nm/nm_rtlchk_frames.txt` is the per-frame delay dump of the Icarus run of `nm/nm_rtlcheck.py`, stopped after 37 frames because a full class takes days; `nm/nm_rtlcmp.py` compares it with the simulator (`nm/nm_rtlcmp.out`). It has no record. `v3/meth_v3.jsonl.prov.json` is in an older format without time and environment. The paired non-inferiority interval (Newcombe's hybrid score interval for paired proportions) and the exact McNemar test are implemented in `v3/rstat.py`; `v3/s1_an.py` is the earlier stand-alone version (`v3/s1_an.out`).

## Development scripts

The repository also contains the scripts of earlier development experiments that are not listed above (v1.x and v2 studies, sweeps, diagnostics and earlier board generators). `pre_v2/` and `pre_v10/` hold earlier versions of the simulator and RTL generators kept for the code comparisons in the provenance records. Absolute paths of the original working directories were replaced by repository-relative paths, and planning notes were removed from code comments; files changed this way are listed in `tools/prov_repo_map.json` with their original and current hashes.

## Not in this repository

* **Large intermediates** (per-image ensemble predictions, MLP members, encoded N-MNIST arrays; ~365 MB, `*.npz`). They are regenerated by the scripts above and are available from the author on request. `v3/h4_an.py`, `v3/ext_ens_an.py` and `r10_diag_an.py` need them (`r10_diag.npz`, `v3/ext_ens*.npz`, `v3/h4_mlp_*.npz`).
* **Datasets** (MNIST, N-MNIST): download as above.
* **Generated RTL and Quartus projects** for runs other than those in `fpga_runs/`: regenerate with the `gen_*.py` generators.
* **Quartus build outputs** (`.sof`, databases): regenerate with `fpga_runs/run_all.tcl` / `compile_only.tcl`. The Windows `.bat` runners contain the original lab paths; edit `Q` and `R` at the top.

## License

Code, RTL and scripts: PolyForm Noncommercial License 1.0.0 (`LICENSE`). Result files: CC BY-NC 4.0 (`LICENSE-DATA.md`). Research, teaching and other noncommercial use is permitted; commercial use needs separate permission (syhuh2003@gm.gist.ac.kr).

## Citation

Please cite the paper if you use this code or these results (`CITATION.cff`).
