"""Paired configuration-minus-AHP summaries for the weight grid; also equal weights from the earlier study."""
from pathlib import Path
from collections import defaultdict
import csv,json,statistics
import numpy as np
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[2]
OUT=ROOT/'reviews/weight-sensitivity-grid-20261114';STRESS=ROOT/'reviews/flow-noise-stress-20261102';EQ=ROOT/'reviews/weight-sensitivity-20261103'
KEYS=['full_recovery','permission_recovery','actual_feedback','review_precision']
LABEL={'full_recovery':'CTR (pp)','permission_recovery':'PR (pp)','actual_feedback':'queries','review_precision':'QAR (pp)'}
SCALE={'full_recovery':100,'permission_recovery':100,'actual_feedback':1,'review_precision':100}
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2))
def interval(values):
 a=np.asarray(values,dtype=float);rng=np.random.default_rng(42);v=a[rng.integers(0,len(a),size=(10000,len(a)))].mean(axis=1)
 return dict(mean=float(a.mean()),ci_low=float(np.quantile(v,.025)),ci_high=float(np.quantile(v,.975)),up=int((a>1e-12).sum()),down=int((a<-1e-12).sum()),tie=int((abs(a)<=1e-12).sum()))
def seed_means(rows,weights):
 g=defaultdict(list)
 for r in rows:g[weights(r),r['dataset'],r['method'],r['seed']].append(r)
 out={}
 for k,v in g.items():
  assert len(v)==3,k
  out[k]={m:statistics.mean(r['metrics'][m] for r in v) for m in KEYS}
 return out
def main():
 assert read(OUT/'execution_complete.json')['passed']
 grid=read(OUT/'grid_index.json')['rows'];assert len(grid)==5832
 ahp=[r for r in read(STRESS/'stress_index.json')['rows'] if r['scenario']=='clean' and r['kind']=='stress']
 eq=read(EQ/'sensitivity_index.json')['rows']
 cells={**seed_means(grid,lambda r:r['weights']),**seed_means(ahp,lambda r:'ahp'),**seed_means(eq,lambda r:'equal')}
 seeds=sorted({k[3] for k in cells});configs=sorted({k[0] for k in cells}-{'ahp'})
 domains=['university','workforce','edocument'];methods=['M0','QSC']
 rows=[];signs=[]
 for w in configs:
  for d in domains:
   for m in methods:
    for k in KEYS:
     diff=[(cells[w,d,m,s][k]-cells['ahp',d,m,s][k])*SCALE[k] for s in seeds]
     rows.append(dict(config=w,dataset=d,method=m,metric=k,level=statistics.mean(cells[w,d,m,s][k] for s in seeds)*SCALE[k],**interval(diff)))
   for k in KEYS:
    gap_ahp=[(cells['ahp',d,'QSC',s][k]-cells['ahp',d,'M0',s][k])*SCALE[k] for s in seeds]
    gap_w=[(cells[w,d,'QSC',s][k]-cells[w,d,'M0',s][k])*SCALE[k] for s in seeds]
    a,b=interval(gap_ahp),interval(gap_w)
    signs.append(dict(config=w,dataset=d,metric=k,qsc_minus_m0_ahp=a['mean'],qsc_minus_m0_config=b['mean'],ci_low=b['ci_low'],ci_high=b['ci_high'],
                      same_sign=bool(np.sign(round(a["mean"],9))==np.sign(round(b["mean"],9))),ahp_ci_excludes_0=bool(a["ci_low"]>0 or a["ci_high"]<0),config_ci_excludes_0=bool(b["ci_low"]>0 or b["ci_high"]<0)))
 base={(d,m,k):statistics.mean(cells['ahp',d,m,s][k] for s in seeds)*SCALE[k] for d in domains for m in methods for k in KEYS}
 write(OUT/'grid_summary.json',dict(baseline_ahp=[dict(dataset=d,method=m,metric=k,level=v) for (d,m,k),v in base.items()],differences=rows,qsc_vs_m0=signs))
 with open(OUT/'grid_differences.csv','w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
 # headline counts
 excl=lambda r:r['ci_low']>0 or r['ci_high']<0
 head={}
 for m in methods:
  for k in KEYS:
   sub=[r for r in rows if r['method']==m and r['metric']==k and r['config']!='equal']
   head[f'{m}.{k}']=dict(comparisons=len(sub),ci_excludes_0=sum(map(excl,sub)),max_abs_mean=max(abs(r['mean']) for r in sub),
                         worst=min(sub,key=lambda r:r['mean'] if k!='actual_feedback' else -r['mean']))
 flips=[s for s in signs if s['config']!='equal' and s['ahp_ci_excludes_0'] and not s['same_sign']]
 sig_lost=[s for s in signs if s['config']!='equal' and s['ahp_ci_excludes_0'] and not s['config_ci_excludes_0']]
 write(OUT/'grid_headline.json',dict(headline=head,sign_flips_of_confirmed_qsc_m0_gaps=flips,confirmed_gaps_whose_ci_now_includes_0=sig_lost))
 plot(rows,configs)
 print(json.dumps({k:{x:v[x] for x in ('comparisons','ci_excludes_0','max_abs_mean')} for k,v in head.items()},indent=1));print('sign flips',len(flips),'ci lost',len(sig_lost))
def plot(rows,configs):
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 domains=['university','workforce','edocument'];metrics=['full_recovery','permission_recovery','actual_feedback']
 order=[c for c in configs if c!='equal']+['equal']
 fig,axes=plt.subplots(len(metrics),len(domains),figsize=(13,15),sharey=True)
 for i,k in enumerate(metrics):
  for j,d in enumerate(domains):
   ax=axes[i][j]
   for off,(m,col) in enumerate((('M0','#9a9a9a'),('QSC','#1f5fa8'))):
    sub={r['config']:r for r in rows if r['dataset']==d and r['method']==m and r['metric']==k}
    y=np.arange(len(order))+(-.18 if m=='M0' else .18)
    x=[sub[c]['mean'] for c in order];lo=[sub[c]['mean']-sub[c]['ci_low'] for c in order];hi=[sub[c]['ci_high']-sub[c]['mean'] for c in order]
    ax.errorbar(x,y,xerr=[lo,hi],fmt='o',ms=3,color=col,elinewidth=1,label=m)
   ax.axvline(0,color='black',lw=.6);ax.set_yticks(np.arange(len(order)));ax.set_yticklabels(order,fontsize=7)
   ax.set_title(f'{d}: {LABEL[k]}',fontsize=9);ax.tick_params(axis='x',labelsize=7)
   if i==0 and j==0:ax.legend(fontsize=7)
 fig.suptitle('Configuration minus AHP weights (mean of 12 seeds, paired 95% CI)',fontsize=11);fig.tight_layout(rect=(0,0,1,.98))
 fig.savefig(OUT/'grid_tornado.png',dpi=200);fig.savefig(OUT/'grid_tornado.pdf')
if __name__=='__main__':main()
