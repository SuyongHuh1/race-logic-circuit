#!/bin/bash
cd v2
while ! grep -q "done v2ext" progress.log; do sleep 30; done
export PYTHONPATH=.
echo "$(date +%H:%M:%S) start r1v2" >> progress.log
python r1v2.py 2 > r1v2.jsonl 2> r1v2.err
echo "$(date +%H:%M:%S) done r1v2" >> progress.log
echo "$(date +%H:%M:%S) start faultv2" >> progress.log
python faultv2.py "[1,2,3,4,5]" '["dead","stuck","drift"]' "[0.05,0.1,0.2,0.3]" > faultv2.jsonl 2> faultv2.err
echo "$(date +%H:%M:%S) done faultv2" >> progress.log
