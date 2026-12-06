cd .
for c in mX_v15_R mX_v22_R; do for s in 101 102 103 104 105 106; do
  grep -q "\"c\": \"$c\", \"seed\": $s," v3/s3m21.jsonl || python3 v3/s3m21.py $c $s v3/s3m21.jsonl
done; done
echo DONE6 >> v3/s3m21.jsonl
