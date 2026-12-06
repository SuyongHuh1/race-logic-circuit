#!/bin/bash
# task tag args...
t=$1; tag=$2; shift 2
python3 improve.py --task $t "$@" > logs/abl_${t}_${tag}.json 2>&1
