cd "$(dirname "$0")/.."
export PYTHONPATH=.
for c in dH_base dfin; do python3 v3/ext.py ensd $c; done; echo "ensd $(date +%H:%M)" >> v3/ext.log
for c in mV3p_nR mX_v15_R; do python3 v3/ext.py ensm $c 201 7; done; echo "ensm $(date +%H:%M)" >> v3/ext.log
for v in E500 E2000 g2 g8 L644860 L12860 of8 of16 cr2; do for k in v3 v15; do python3 v3/s3d21.py x${k}_$v v3/ext_d.jsonl; done; echo "d $v $(date +%H:%M)" >> v3/ext.log; done
for c in mxv3_E250 mxv15_E250; do for s in 101 102 103 104 105 106; do python3 v3/s3m21.py $c $s v3/s3m21.jsonl; done; echo "$c $(date +%H:%M)" >> v3/ext.log; done
for c in mV3p_nR mX_v15_R; do python3 v3/ext.py ensm $c 301 30; echo "cfgE $c $(date +%H:%M)" >> v3/ext.log; done
echo ALLDONE >> v3/ext.log
