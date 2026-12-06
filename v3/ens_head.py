import numpy as np, itertools
Z=np.load('./r10_diag.npz')
def L(f): q=np.load(f); return q['p'],q['s']
def met(P,S,y):
    C=P==y[None]; s=C.mean(); o=C.any(0).mean(); e=(S.sum(0).argmax(1)==y).mean(); return s,o,e
rows=[('digits base [80,60] vs MLP16','yv_d',L('ext_ensd_dH_base.npz'),(Z['md_p'],Z['md_s'])),
      ('digits small [40,30] vs MLP9','yv_d',L('ext_ensd_dH_base_small.npz'),L('ext_mlp_d_small.npz')),
      ('MNIST base [96,60] vs MLP6','yv_m',L('ext_ensm_mV3p_nR_201.npz'),(Z['mm_p'],Z['mm_s'])),
      ('MNIST train1024 vs MLP6','yv_m',L('ext_ensm_mV3p_nR_201_n1024.npz'),L('ext_mlp_m_n1024.npz'))]
import os
if os.path.exists('ext_ensm_mV3p_nR_201_large.npz') and os.path.exists('ext_mlp_m_large.npz'):
    rows.append(('MNIST large [192,120] vs MLP10','yv_m',L('ext_ensm_mV3p_nR_201_large.npz'),L('ext_mlp_m_large.npz')))
for name,yk,(RP,RS),(MP,MS) in rows:
    y=Z[yk]; rs,ro,re=met(RP,RS,y); ms,mo,me=met(MP,MS,y)
    rng=np.random.default_rng(0); N=len(y); D=[];G=[]
    for _ in range(2000):
        i=rng.integers(0,N,N); a=met(RP[:,i],RS[:,i],y[i]); b=met(MP[:,i],MS[:,i],y[i]); D.append(a[2]-b[2]); G.append((a[2]-a[0])-(b[2]-b[0]))
    lo,hi=np.percentile(D,[2.5,97.5]); glo,ghi=np.percentile(G,[2.5,97.5])
    print('%-32s race single %.1f head %.1f gain %.1f real %.2f | MLP single %.1f head %.1f gain %.1f real %.2f | ens diff %+.2f [%+.2f,%+.2f] gain diff %+.1f [%+.1f,%+.1f]'%(
        name,100*rs,100*(ro-rs),100*(re-rs),(re-rs)/(ro-rs),100*ms,100*(mo-ms),100*(me-ms),(me-ms)/(mo-ms),100*np.mean(D),100*lo,100*hi,100*np.mean(G),100*glo,100*ghi))
