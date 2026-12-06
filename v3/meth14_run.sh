cd .
until grep -q ALLDONE v3/s5.log; do sleep 30; done
export PYTHONPATH=. PHYS_V3=1 PHYS_V14=1 SIG1=0.5
( for r in zero mq600 quiet quiet3 evalk rep3 consol; do echo "xor 16,16 $r"; echo "parity3 16,16,16 $r"; done ) | \
  xargs -P 2 -L1 sh -c 'PHYS_L=$1 python meth_check2.py $0 0 $2 0 30 > v3/meth14/$0_$2.jsonl 2> v3/meth14/$0_$2.err'
echo DONE > v3/meth14/DONE
