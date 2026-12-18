"""Colour figure: (a) requests of two activation batches before and after incremental mining; (b) unmet demand per batch."""
from pathlib import Path
import json,statistics,sys
import numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[2];sys.path.insert(0,str(BASE))
from decisions import table
OUT=ROOT/'reviews/fig-request-change-20261116';STRESS=ROOT/'reviews/flow-noise-stress-20261102/stress'
STREAM='edocument_31140_diverse';BATCHES=(2,4)
# states: 0 permitted (correct), 1 denied invalid (correct), 2 valid but denied, 3 valid, granted by this batch's mining, 4 over-granted
COLORS=['#009E73','#E4E4E1','#D55E00','#0072B2','#000000']
LABELS=['Permitted (valid)','Denied (invalid request)','Denied but valid (unmet demand)','Granted by mining in this batch','Over-granted']
METHOD={'S0':dict(color='#6E6E6E',ls='--'),'M0':dict(color='#A6508A',ls='-'),'QSC':dict(color='#0072B2',ls='-')}
def state(r,after):
 if after:
  if r['after'] and not r['truth']:return 4
  if r['truth'] and r['after'] and not r['before']:return 3
  return 0 if r['after'] else (2 if r['truth'] else 1)
 return 0 if r['before'] else (2 if r['truth'] else 1)
def grid(ax,rows,after,title):
 v=np.array([state(r,after) for r in rows]).reshape(10,12)
 ax.pcolormesh(np.arange(-.5,12),np.arange(-.5,10),v,cmap=ListedColormap(COLORS),vmin=-.5,vmax=4.5,edgecolors='white',linewidth=1.2)
 ax.set_xlim(-.5,11.5);ax.set_ylim(9.5,-.5);ax.set_aspect('equal')
 ax.tick_params(which='both',length=0,labelbottom=False,labelleft=False)
 for s in ax.spines.values():s.set_visible(False)
 n2=int((v==2).sum());n3=int((v==3).sum())
 ax.set_title(title,fontsize=8.5,pad=3)
 ax.text(5.5,10.05,f'unmet {n2}'+(f' · newly granted {n3}' if after else ''),ha='center',va='top',fontsize=7.5,color='#333333')
def main():
 res=json.loads((OUT/'per_batch.json').read_text())
 cells={m:table(STRESS/f'{STREAM}_{m}_clean') for m in ('M0','QSC')}
 fig=plt.figure(figsize=(7.2,8.0),dpi=200)
 gs=fig.add_gridspec(3,3,height_ratios=[1,1,1.1],hspace=.62,wspace=.08,left=.05,right=.98,top=.865,bottom=.065)
 for i,t in enumerate(BATCHES):
  q=[r for r in cells['QSC'] if r['batch']==t];m=[r for r in cells['M0'] if r['batch']==t]
  assert [r['id'] for r in q]==[r['id'] for r in m]
  grid(fig.add_subplot(gs[i,0]),q,False,f'Batch {t}: before mining ($P_{{{t}}}$)')
  grid(fig.add_subplot(gs[i,1]),m,True,f'Batch {t}: after M0 ($P_{{{t+1}}}$)')
  grid(fig.add_subplot(gs[i,2]),q,True,f'Batch {t}: after QSC ($P_{{{t+1}}}$)')
 fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(COLORS[:4],LABELS[:4])],loc='upper center',ncol=2,fontsize=7.5,frameon=False,bbox_to_anchor=(.5,.995),handlelength=1.2)
 fig.text(.01,.905,'(a) eDocument, seed 31140: the 120 requests of batches 2 and 4 (same cell = same request)',fontsize=8,weight='bold')
 sub=gs[2,:].subgridspec(1,3,wspace=.28)
 for j,d in enumerate(['university','workforce','edocument']):
  ax=fig.add_subplot(sub[0,j])
  for meth,st in METHOD.items():
   c=[r for r in res if r['dataset']==d and r['method']==meth]
   # mean of strategies within seed, then over seeds
   seeds=sorted({r['seed'] for r in c})
   y=np.array([[statistics.mean(r['batches'][t]['unmet_before'] for r in c if r['seed']==s) for t in range(8)] for s in seeds])
   rng=np.random.default_rng(42);boot=y[rng.integers(0,len(seeds),(10000,len(seeds)))].mean(1)
   lo,hi=np.quantile(boot,[.025,.975],axis=0)
   ax.fill_between(range(8),lo,hi,color=st['color'],alpha=.15,lw=0)
   ax.plot(range(8),y.mean(0),color=st['color'],ls=st['ls'],lw=1.6,marker='o',ms=3,label=meth)
  for b in (2,4):ax.axvline(b,color='#BBBBBB',lw=.8,zorder=0)
  ax.set_title(d.capitalize() if d!='edocument' else 'eDocument',fontsize=8.5,pad=3)
  ax.set_xticks(range(8));ax.tick_params(labelsize=7,length=2);ax.set_xlabel('Batch t',fontsize=7.5)
  ax.set_ylim(-2,56);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#EEEEEE',lw=.6)
  if j==0:ax.set_ylabel('Valid requests denied',fontsize=7.5)
  if j==2:ax.legend(fontsize=7,frameon=False,loc='upper right')
 top=ax.get_position().y1
 fig.text(.01,top+.045,'(b) Valid requests denied per batch, all 324 clean runs (mean, 95% CI); grey lines: target activations',fontsize=8,weight='bold')
 for ext in ('png','pdf'):fig.savefig(OUT/f'fig_request_change.{ext}')
 print('saved')
if __name__=='__main__':main()
