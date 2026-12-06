import numpy as np, sys
L=[l.split() for l in open('./fpga_runs/dl1/dl_sweep.txt') if l[:1] in 'MJ']
W=(1<<20)*20e-9; D={}; J=[]
for kind,ps,ln,tp,r,p,ms in L:
    c=int(p,16)&0xffffffff
    if not c: continue
    ns=W/(2*c)*1e9
    if kind=='J': J.append(ns)
    else: D.setdefault((int(ps),int(ln)),{}).setdefault(int(tp),[]).append(ns)
for k in sorted(D):
    t=D[k]; taps=sorted(t); m=np.array([np.mean(t[i]) for i in taps]); s=np.array([np.std(t[i]) for i in taps]); st=np.diff(m)
    print(k,'taps',len(taps),'loop tap0 %.3f ns, last %.3f'%(m[0],m[-1]),'| step mean %.3f min %.3f max %.3f ns'%(st.mean(),st.min(),st.max()) if len(st) else '','| monotone',bool((st>0).all()) if len(st) else '-','| repeat sd max %.4f ns'%s.max())
if J: print('jitter: n',len(J),'mean %.4f sd %.5f ns'%(np.mean(J),np.std(J)))
