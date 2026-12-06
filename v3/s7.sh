cd .
for a in "v3 1" "v3 2" "v3 3" "v15 101" "v15 102" "v15 103"; do python3 v3/s7_mfinals.py $a; echo "$a $(date +%H:%M)" >> v3/s7.log; done
echo FINALS >> v3/s7.log
