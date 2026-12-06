cd "$(dirname "$0")/.."; export PYTHONPATH=.
EXT_L=40,30 EXT_TAG=_small python3 v3/ext.py ensd dH_base; python3 v3/ext_mlp.py d 9 0 d_small; echo "a $(date +%H:%M)" >> v3/ens3.log
EXT_NTR=1024 EXT_TAG=_n1024 python3 v3/ext.py ensm mV3p_nR 201 7; python3 v3/ext_mlp.py m 6 1024 m_n1024; echo "c $(date +%H:%M)" >> v3/ens3.log
EXT_L=192,120 EXT_TAG=_large python3 v3/ext.py ensm mV3p_nR 201 7; python3 v3/ext_mlp.py m 10 4096 m_large; echo "b $(date +%H:%M)" >> v3/ens3.log
echo DONE >> v3/ens3.log
