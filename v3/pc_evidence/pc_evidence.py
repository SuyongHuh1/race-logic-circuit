"""Collect evidence from the lab PC (Quartus reports, phh1 ambient log) into one JSON."""
import json,re,os,collections
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # run from anywhere
Q='quartus'; out={}
def alm(d):
    s=open(f'{Q}/{d}/race_fpga.fit.summary').read()
    a=int(re.search(r'Logic utilization \(in ALMs\) : ([\d,]+)',s).group(1).replace(',',''))
    r=int(re.search(r'Total registers : (\d+)',s).group(1)); return a,r
def fmax(d):
    p=f'{Q}/{d}/race_fpga.sta.rpt'
    if not os.path.exists(p): return None
    t=open(p).read(); v=[]
    for m in re.finditer(r'Model Fmax Summary\s*;.*?\n(.*?)\n\n',t,re.S):
        v+= [float(x) for x in re.findall(r';\s*([\d.]+) MHz\s*;\s*[\d.]+ MHz\s*;\s*clk50',m.group(1))]
    return min(v) if v else None
for d in sorted(os.listdir(Q)):
    a,r=alm(d); out[d]=dict(alm=a,util=round(100*a/41910,1),regs=r,fmax_worst_MHz=fmax(d))
out['derived']=dict(
  aggressive=dict(v15=out['rt15'],v3=out['rt3'],alm_ratio=round(out['rt3']['alm']/out['rt15']['alm']-1,4),dregs=out['rt3']['regs']-out['rt15']['regs']),
  default=dict(v15=out['v15_5x1_f0'],v3=out['v3s_5x1_f0'],alm_ratio=round(out['v3s_5x1_f0']['alm']/out['v15_5x1_f0']['alm']-1,4),dregs=out['v3s_5x1_f0']['regs']-out['v15_5x1_f0']['regs']),
  alm_per_edge_v15=(out['pfp1']['alm']-out['pfx1']['alm'])/(190-130),
  alm_per_edge_v3=(out['php1']['alm']-out['phx1']['alm'])/(190-130),
  heater_alm=out['phh2']['alm']-out['phh1']['alm'], heater_util=out['phh2']['util'],
  digits_util=[out[f'dv3s{i}']['util'] for i in range(1,6)])
# phh1: heater removed by synthesis -> reference ring counts show ambient drift only
L=[l.split() for l in open('phh1_b1h.txt') if l[:1] in 'RHOGBFS']
c=[int(x[4]) for x in L]; t=[int(x[3]) for x in L]
g=collections.OrderedDict()
for x in L:
    if x[0]=='R': g.setdefault(x[1],[]).append(int(x[4]))
Rm=[sum(v)/len(v) for v in g.values()]
out['phh1_ambient']=dict(n=len(c),span_min=round((t[-1]-t[0])/60000,1),range_pct=round(100*(max(c)-min(c))/min(c),3),
   ref_block_means=Rm,first_last_ref_pct=round(100*(Rm[-1]-Rm[0])/Rm[0],3))
json.dump(out,open('pc_evidence.json','w'),indent=1); print(json.dumps(out['derived'],indent=1)); print(out['phh1_ambient'])
