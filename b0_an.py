import numpy as np, json
L=open('./fpga_runs/b0/b0.txt').read().split('\n')
W=2**20*20.0  # ns
ring=np.zeros((2,64,2)); X=np.zeros((2,64,64),int)
for l in L:
    p=l.split()
    if not p: continue
    v=int(p[4],16); cnt=v&0xffffffff; thA=(v>>32)&1; thB=(v>>33)&1; dn=(v>>34)&1
    if p[0]=='R': ring[int(p[1]),int(p[2]),int(p[3])]=W/(2*cnt) if cnt else np.nan
    else: X[int(p[1]),int(p[2]),int(p[3])]=thA+2*thB
d=ring.mean(2); rep=np.abs(ring[:,:,0]-ring[:,:,1]).max()
print('loop delay A %.2f..%.2f B %.2f..%.2f ns, repeat diff max %.3f ns'%(d[0,0],d[0,-1],d[1,0],d[1,-1],rep))
D=d[0][:,None]-d[1][None,:]   # dA(a)-dB(b)
out={}
for code,name in [(0,'neither'),(1,'A second'),(2,'B second'),(3,'both')]:
    m=X==code; out[name]=int(m.sum())
    if m.sum(): print(name,m.sum(),'Delta range %.2f..%.2f'%(np.broadcast_to(D,X.shape)[m].min(),np.broadcast_to(D,X.shape)[m].max()))
# transition: sort by Delta, find region where outcome not deterministic
Dv=np.broadcast_to(D,X.shape).ravel(); Xv=X.ravel(); o=np.argsort(Dv); Dv=Dv[o]; Xv=Xv[o]
lastB=Dv[Xv==2].max(); firstA=Dv[Xv==1].min()
print('B-second up to %.3f, A-second from %.3f -> overlap/gap %.3f ns'%(lastB,firstA,lastB-firstA))
amb=(Dv>=min(lastB,firstA))&(Dv<=max(lastB,firstA))
# smooth estimate: fraction of A-second in bins
bins=np.arange(Dv.min(),Dv.max(),0.05); idx=np.digitize(Dv,bins)
fr=[];
for k in range(1,len(bins)):
    s=Xv[idx==k]
    if len(s)>=4: fr.append((bins[k-1],(s==1).mean(),(s==2).mean(),(s==0).mean(),(s==3).mean(),len(s)))
fr=np.array(fr)
tr=fr[(fr[:,1]>0.02)&(fr[:,1]<0.98)]
print('bins with mixed outcome (5-95%%): %.2f..%.2f ns'%(tr[:,0].min(),tr[:,0].max()+0.05) if len(tr) else 'none')
# 10-90 width via logistic fit on |pA vs Delta|
from scipy.optimize import curve_fit
sel=(Xv==1)|(Xv==2); y=(Xv[sel]==1).astype(float); x=Dv[sel]
f=lambda x,x0,s:1/(1+np.exp(-(x-x0)/s))
(x0,s),_=curve_fit(f,x,y,p0=[np.median(x),0.1])
print('logistic: skew %.3f ns, scale %.4f ns, 10-90 width %.3f ns'%(x0,s,4.394*abs(s)))
# pass-to-pass consistency
same=(X[0]==X[1]).mean(); print('pass agreement %.4f'%same)
json.dump(dict(dA=d[0].tolist(),dB=d[1].tolist(),counts=out,skew=x0,scale=abs(s),w1090=4.394*abs(s),pass_agree=same,overlap=lastB-firstA,ring_rep=rep),open('b0_res.json','w'))
np.save('b0_fr.npy',fr)
