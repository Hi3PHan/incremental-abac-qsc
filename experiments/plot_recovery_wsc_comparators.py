"""Render all frozen comparator points, without selecting on test labels."""
from pathlib import Path
import sys
import json
import shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.run_recovery_wsc import OUT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    rows=json.loads((OUT/'summary.json').read_text())
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharey=True)
    for ax,(family,rep) in zip(axes.ravel(),[(f,r) for f in ['eWorkforce','e-doc'] for r in ['R0','R1']]):
        for method in ['Patterns_P','Patterns_opt','Witness_opt','A','B','Failure_old']:
            points=[r for r in rows if r['family']==family and r['representation']==rep and r['supervision']=='sparse_05' and r['method']==method and r['body']==3 and r['role']=='test' and r['scope']=='universe']
            points=sorted(points,key=lambda r:r['wsc']['mean'])
            ax.plot([r['wsc']['mean'] for r in points],[100*r['recall']['mean'] for r in points],
                'o-' if len(points)>1 else '^',label=method,markersize=6)
            for r in points:
                if r['precision']['mean'] is None or r['precision']['mean']<.9:
                    ax.scatter(r['wsc']['mean'],100*r['recall']['mean'],marker='x',color='black',s=60,zorder=10)
        ax.set_title(f'{family} / {rep}');ax.set_xlabel('ORAL2 WSC');ax.set_ylabel('Recall (%)');ax.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=6,loc='lower center',fontsize=8)
    fig.suptitle('All frozen test comparators, body 3 (CART natural depth); x: mean precision <90%')
    fig.tight_layout(rect=[0,.05,1,.96])
    for extension in ['png','pdf']:
        old=OUT/f'recovery_wsc.{extension}'
        if old.exists():shutil.copyfile(old,OUT/f'recovery_wsc_search_only.{extension}')
    fig.savefig(OUT/'recovery_wsc.png',dpi=180);fig.savefig(OUT/'recovery_wsc.pdf');plt.close(fig)


if __name__=='__main__':main()
