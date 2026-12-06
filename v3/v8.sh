cd "$(dirname "$0")/.."; log(){ echo "$1 $(date +%H:%M)" >> v3/v8.log; }
python3 tools/prov.py v3/test_v3.json -- bash -c "python3 v3/test_v3.py > v3/test_v3_v8.out 2>&1"; log test_v3
python3 tools/prov.py r2_results.json -- bash -c "python3 r2_baselines.py > r2_v8.out 2>&1"; log r2
python3 tools/prov.py s4nn_mnist.out -- bash -c "python3 s4nn_mnist.py 60 > s4nn_mnist.out 2>&1"; log s4nn
log V8DONE
