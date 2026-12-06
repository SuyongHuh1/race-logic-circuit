cd "$(dirname "$0")/.."; export PYTHONPATH=.
for c in xv3_L9660 xv15_L9660; do python3 v3/ext.py ensd $c; done; echo "size $(date +%H:%M)" >> v3/ens2.log
for c in dH_base dfin; do python3 v3/ext.py ensd $c 108; done; echo "seeds $(date +%H:%M)" >> v3/ens2.log
echo DONE >> v3/ens2.log
