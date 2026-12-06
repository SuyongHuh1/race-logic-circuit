#!/bin/bash
# V7 (pre-registered plan doc 2026-12-06 03:56 KST). Each result wrapped by tools/prov.py.
cd "$(dirname "$0")/.."; log(){ echo "$1 $(date +%H:%M)" >> v3/v7.log; }
P="python3 tools/prov.py"
$P v3/s5_r10m_v3.out -- bash -c "python3 v3/s5_r10m_v3.py > v3/s5_r10m_v3.out 2>&1"; log jacc
rm -f v3/v7_dH_LF.jsonl v3/v7_dH_noS.jsonl v3/v7_mH_LF.jsonl
$P v3/v7_dH_LF.jsonl -- python3 v3/s3d21.py dH_LF v3/v7_dH_LF.jsonl; log dH_LF
$P v3/v7_dH_noS.jsonl -- python3 v3/s3d21.py dH_noS v3/v7_dH_noS.jsonl; log dH_noS
$P v3/verif_v3_sens.json -- python3 v3/verif_v3.py sens; log sens
$P v3/v7_mH_LF.jsonl -- bash -c "for s in 101 102 103 104 105 106; do python3 v3/s3m21.py mH_LF \$s v3/v7_mH_LF.jsonl; done"; log mH_LF
log ALLDONE
