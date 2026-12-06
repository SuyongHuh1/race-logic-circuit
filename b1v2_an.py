import json, numpy as np
def dec(tag):
    R=[]; D={}
    for l in open(f'./fpga_runs/{tag}/b1.txt'):
        p=l.split()
        if p[0]=='D': v=int(p[3],16); D[int(p[2])]=(v>>32)&0x3f; continue
        v=int(p[2],16)
        R.append(dict(kind=p[0],idx=int(p[1]),done=(v>>84)&1,allfire=(v>>83)&1,ep=(v>>70)&0x1fff,hits=(v>>62)&0xff,h0=(v>>54)&0xff,ntok=(v>>38)&0xffff,cyc=v&0xffffffff))
    return R,D
out={}
for tag,N in [('b1x0v2',4),('b1p0v2',8)]:
    R,D=dec(tag); m=json.load(open(f'fpga_runs/{tag}/meta.json'))
    S=[r for r in R if r['kind']=='S'][:32]; F=[r for r in R if r['kind']=='F']; Rep=[r for r in R if r['kind']=='S'][32:]
    sol=[r for r in S if r['hits']==N]
    eps=np.array([r['ep'] for r in sol]); us=np.array([r['cyc']*0.02 for r in sol])
    print(tag,'solved %d/%d'%(len(sol),len(S)),'allfire all',all(r['allfire'] for r in R),'done all',all(r['done'] for r in R))
    print('  epochs median %d [%d..%d], time median %.0f us [%.0f..%.0f]'%(np.median(eps),eps.min(),eps.max(),np.median(us),us.min(),us.max()))
    print('  h0 (after epoch 0) learning:',sorted(r['h0'] for r in S))
    print('  frozen: final hits',[r['hits'] for r in F],'ep',[r['ep'] for r in F][:3])
    print('  repeats idx0:',[(r['ep'],r['hits']) for r in Rep],'first idx0',(S[0]['ep'],S[0]['hits']))
    d0=np.array(m['d0']); d=np.array([D[k] for k in range(m['E'])]) if D else None
    if d is not None: print('  idx0 delays: changed %d/%d, at tap63 %d, at 0 %d, mean |dd| %.1f'%((d!=d0).sum(),len(d),(d==63).sum(),(d==0).sum(),np.abs(d-d0).mean()))
    out[tag]=dict(S=S,F=F,Rep=Rep,d=None if d is None else d.tolist())
json.dump(out,open('b1v2_board.json','w'))
