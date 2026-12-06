import zipfile, numpy as np, sys, re
U='./data/N_MNIST/'
def feats(raw):
    b=np.frombuffer(raw,np.uint8).reshape(-1,5)
    x=b[:,0].astype(np.int64);y=b[:,1].astype(np.int64);p=(b[:,2]>>7).astype(np.int64)
    t=((b[:,2].astype(np.int64)&127)<<16)|(b[:,3].astype(np.int64)<<8)|b[:,4]
    m=(x<34)&(y<34); x,y,p,t=x[m],y[m],p[m],t[m]
    seg=np.minimum(t//105000,2)
    idx=((y//2)*17+(x//2))*2+p            # 17x17x2 = 578
    F=np.full(578,10**7,np.int64); np.minimum.at(F,idx,t)
    F3=np.full(578*3,10**7,np.int64); np.minimum.at(F3,seg*578+idx,t-seg*105000)
    C=np.bincount(idx,minlength=578)
    return F.clip(0,65535*8)//8, F3.clip(0,65535*8)//8, C   # 8 us units, cap
out={}
for nm,files in [('test',['Test.zip']),('train',[f'train_{d}.zip' for d in range(10)])]:
    Fs=[];F3s=[];Cs=[];ys=[];ids=[]
    for f in files:
        z=zipfile.ZipFile(U+f)
        for n in z.namelist():
            if not n.endswith('.bin'): continue
            d=int(n.split('/')[-2]); i=int(n.split('/')[-1][:-4])
            a,b3,c=feats(z.read(n)); Fs.append(a);F3s.append(b3);Cs.append(c);ys.append(d);ids.append(i)
        print(nm,f,len(ys),flush=True)
    o=np.argsort(ids,kind='stable')
    np.savez_compressed(f'nm_{nm}.npz',F=np.array(Fs,np.uint16)[o],F3=np.array(F3s,np.uint16)[o],C=np.array(Cs,np.uint16)[o],y=np.array(ys,np.uint8)[o],id=np.array(ids,np.int32)[o])
