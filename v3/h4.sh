cd "$(dirname "$0")/.."; export PYTHONPATH=.
log() { echo "$1 $(date +%H:%M)" >> v3/h4.log; }
# MLP first (shared)
for a in "m 3 1024 m_s_1024" "m 6 1024 m_b_1024" "m 10 1024 m_l_1024" "m 3 4096 m_s_4096" "m 6 4096 m_b_4096" "m 10 4096 m_l_4096" "d 9 0 d_s" "d 14 0 d_b" "d 25 0 d_l"; do python3 v3/ext_mlp2.py $a >> v3/h4.out 2>&1; done; log MLP
for c in mV3p_nR mX_v15_R; do
  for Lt in "48,30 s" "96,60 b" "192,120 l"; do set -- $Lt
    for n in 1024 4096; do for s0 in 401 408 415; do EXT_L=$1 EXT_NTR=$n EXT_TAG=_h4_$2_$n python3 v3/ext.py ensm $c $s0 7 >> v3/h4.out 2>&1; done; done; log "m $c $2"; done; done
for c in dH_base dfin; do
  for Lt in "40,30 s" "80,60 b" "160,120 l"; do set -- $Lt
    for s0 in 501 508 515; do EXT_L=$1 EXT_TAG=_h4_$2 python3 v3/ext.py ensd $c $s0 >> v3/h4.out 2>&1; done; log "d $c $2"; done; done
log ALLDONE
