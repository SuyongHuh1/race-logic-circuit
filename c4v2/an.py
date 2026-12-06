import json, numpy as np
from scipy.stats import fisher_exact, mannwhitneyu
R=[json.loads(l) for l in open('c4v2/res.jsonl') if l.startswith('{')]
conds=[('xorshift','seq'),('numpy','seq'),('xorshift','shuffle'),('xorshift','stride')]
res={}
for E in (1500,3000):
  for c in conds:
    r=sorted([x for x in R if x['E']==E and (x['rand'],x['order'])==c],key=lambda x:x['seed'])
    st=[x['stop'] for x in r]; ep=[x['epochs'] for x in r if x['stop']]
    s10=sum(st[:10])
    res[(E,c)]=r
    print(E,c,'n',len(r),'stop',sum(st),'/',len(r),'first10',s10,'/10','cap',len(r)-sum(st),
      'med_ep',np.median(ep) if ep else None,'strict1',sum(x['strict']==1 for x in r),'meanstrict',round(np.mean([x['strict'] for x in r]),4),'meanmarg',round(np.mean([x['marg'] for x in r]),4),
      'falsestop',sum(x['stop'] and x['strict']<1 for x in r))
def fx(a,b,E):
  A=sum(x['stop'] for x in res[(E,a)]);B=sum(x['stop'] for x in res[(E,b)]);n=40
  return A,B,fisher_exact([[A,n-A],[B,n-B]])[1]
def mw(a,b,E):
  ea=[x['epochs'] for x in res[(E,a)] if x['stop']];eb=[x['epochs'] for x in res[(E,b)] if x['stop']]
  return mannwhitneyu(ea,eb).pvalue
for E in (1500,3000):
  for a,b in [(conds[0],conds[1]),(conds[0],conds[2]),(conds[0],conds[3]),(conds[2],conds[3])]:
    print(E,a,'vs',b,'fisher',fx(a,b,E),'MW epochs p',round(mw(a,b,E),4))
# paired per seed
for E in (1500,3000):
  a=[x['stop'] for x in res[(E,conds[0])]];b=[x['stop'] for x in res[(E,conds[1])]]
  print(E,'xs-only',sum(x and not y for x,y in zip(a,b)),'np-only',sum(y and not x for x,y in zip(a,b)))
