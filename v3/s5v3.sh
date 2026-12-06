cd "$(dirname "$0")/.."
export PYTHONPATH=.
for c in dH_base dfin; do python3 v3/s5v3.py fault $c v3/s5v3_fault.jsonl; echo "fault $c $(date +%H:%M)" >> v3/s5v3.log; done
for a in A1_nojitter A2_fixed_k5 A4_stride_order A5_margin0 A6_skip A7_shared_rail_parents A8_binary_input A9_orig_output; do python3 v3/s5v3.py r1 $a v3/s5v3_r1.jsonl; echo "r1 $a $(date +%H:%M)" >> v3/s5v3.log; done
for c in dH_base dfin; do for w in 0.5 0.25 0.125 0.0625; do python3 v3/s5v3.py loc $c $w v3/s5v3_loc.jsonl; done; echo "loc $c $(date +%H:%M)" >> v3/s5v3.log; done
for c in dH_base dfin; do python3 v3/s5v3.py x3 $c v3/s5v3_x3.jsonl; python3 v3/s5v3.py r10 $c v3/s5v3_r10.jsonl; echo "x3r10 $c $(date +%H:%M)" >> v3/s5v3.log; done
echo ALLDONE >> v3/s5v3.log
