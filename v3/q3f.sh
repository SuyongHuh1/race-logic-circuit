cd .
for c in dx_g2 dx_g8 dx_of8 dx_of16 dx_ot3 dx_ot5 dx_fan8 dx_e2000; do PYTHONPATH=. python v3/s3d.py $c v3/s3d.jsonl; done
echo DONE6 >> v3/s3d.jsonl
