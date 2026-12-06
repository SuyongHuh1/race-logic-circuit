#!/bin/bash
t=$1; tag=$2; shift 2
python3 race_int_runner.py --task $t "$@" > logs/int_${t}_${tag}.json 2>&1
