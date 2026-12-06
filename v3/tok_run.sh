cd .
for pair in "k1 v15" "k1_esc40 esc40" "nocap kcap_off" "tok_round tok_round" "tok_ceil tok_ceil"; do
  set -- $pair
  env -i PATH=$PATH HOME=$HOME ONLYG=7x2 NUMBA_CACHE_DIR=/tmp/nb_t_$1 python v3/esc_dev.py $1 v3/tok7b.jsonl
  env -i PATH=$PATH HOME=$HOME PYTHONPATH=. NUMBA_CACHE_DIR=/tmp/nb_tx_$2 python v3/xor15.py $2 xor >> v3/tokxb.jsonl
done
echo DONE >> v3/tokxb.jsonl
