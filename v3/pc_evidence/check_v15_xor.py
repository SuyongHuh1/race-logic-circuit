# Compare v1.5 digital truth-table board dumps (xor{0-4}v15) with golden expected delays; report solved seeds.
import json,sys,os
R=sys.argv[1]; out={}
for i in range(5):
    t=f'xor{i}v15'; e=json.load(open(f'{R}/{t}/expected.json'))
    D={}
    for l in open(f'{R}/{t}/dump.txt'):
        p=l.split()
        if p and p[0]=='D': D[int(p[1])]=int(p[2][-2:],16)&0x3f
    board=[D[k] for k in range(e['TOT'])]
    out[t]=dict(TOT=e['TOT'],match=sum(a==b for a,b in zip(board,e['final'])),hits=e['hits'],N=e['N'],stop_ep=e['stop_ep'],solved=e['hits']==e['N'])
print(json.dumps(out,indent=1))
