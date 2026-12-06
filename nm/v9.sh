# V9 (pre-registered 12-06 14:20): N-MNIST with the v1.5 MNIST final configuration, E1, seeds 101-106, validation + official test.
cd "$(dirname "$0")/.."
rm -f nm/v15_test.jsonl
NM_VER=v15 python3 tools/prov.py nm/v15_test.jsonl -- bash -c "for s in 101 102 103 104 105 106; do python3 nm/nm_run.py E1 \$s nm/v15_test.jsonl test || exit 1; done" > nm/v15_test.out 2>&1
echo V9DONE >> nm/v15_test.out
