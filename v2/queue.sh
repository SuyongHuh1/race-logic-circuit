#!/bin/bash
cd v2
while ! grep -q "done multiboard" progress.log; do sleep 30; done
export EVM=2 PYTHONPATH=.
echo "$(date +%H:%M:%S) start v2ext" >> progress.log
python v2ext.py > v2ext.out 2> v2ext.err
echo "$(date +%H:%M:%S) done v2ext rc=$?" >> progress.log
