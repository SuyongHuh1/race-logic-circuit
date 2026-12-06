#!/bin/bash
cd v2
export EVM=2 PYTHONPATH=.
for s in v13test v12test p25 fb fb2 diag25 noskip outfan multiboard; do
  echo "$(date +%H:%M:%S) start $s" >> progress.log
  python $s.py > $s.out 2> $s.err
  echo "$(date +%H:%M:%S) done $s rc=$?" >> progress.log
done
