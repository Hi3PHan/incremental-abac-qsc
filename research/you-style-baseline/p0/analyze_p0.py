"""Analysis for the p0 variant (reads output_p0, matched_output_p0 and the old outputs; writes summary_p0.json)."""
import json,statistics as st,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;B=H.parent
def read(p):return json.loads(Path(p).read_text())
def load(d,flows):
    out={}
    for r in read(d/'you_index.json')['rows']:
        if r['flow'] in flows:out[(r['dataset'],r['seed'],r['strategy'],r['flow'])]=read(r['file'])
    return out
def interval(v):
    a=np.asarray(v,float);rng=np.random.default_rng(42);m=a[rng.integers(0,len(a),size=(10000,len(a)))].mean(axis=1)
    return dict(mean=float(a.mean()),ci_low=float(np.quantile(m,.025)),ci_high=float(np.quantile(m,.975)))
DOM=['university','workforce','edocument'];SEEDS=list(range(31138,31150));STR=['tail','diverse','random']
KEYS=['macro_f1','false_grants','false_denials','over_grant','supervision_used']
def cells(rows,flow):
    return {(d,s):{k:st.mean(rows[(d,s,t,flow)]['metrics'][k] for t in STR) for k in KEYS} for d in DOM for s in SEEDS}
new=load(H/'output_p0',{'RF','SGD','QSC'});old=load(B/'output',{'RF','SGD','QSC'})
newm=load(H/'matched_output_p0',{'RF-random','RF-uncertainty','SGD-random','SGD-uncertainty'});oldm=load(B/'matched/output',{'RF-random','RF-uncertainty','SGD-random','SGD-uncertainty'})
bound={'university':3.27,'workforce':-0.28,'edocument':-1.49}  # p0_bound.py upper bound on RF-QSC (pp)
res=dict(levels={},vs_qsc={},old_vs_new={},matched={},bound_rf_minus_qsc_pp=bound,n_streams=108)
q=cells(new,'QSC');qo=cells(old,'QSC')
for d in DOM:assert all(q[(d,s)]==qo[(d,s)] for s in SEEDS),'stored QSC changed'
def lvl(c,d):return {k:st.mean(c[(d,s)][k] for s in SEEDS) for k in KEYS}
for flow in['RF','SGD']:
    cn=cells(new,flow);co=cells(old,flow)
    for d in DOM:
        res['levels'][f'{d}/{flow}/new']=lvl(cn,d);res['levels'][f'{d}/{flow}/old']=lvl(co,d)
        res['vs_qsc'][f'{d}/{flow}/new']=interval([100*(cn[(d,s)]['macro_f1']-q[(d,s)]['macro_f1']) for s in SEEDS])
        res['vs_qsc'][f'{d}/{flow}/old']=interval([100*(co[(d,s)]['macro_f1']-q[(d,s)]['macro_f1']) for s in SEEDS])
        res['old_vs_new'][f'{d}/{flow}']=interval([100*(cn[(d,s)]['macro_f1']-co[(d,s)]['macro_f1']) for s in SEEDS])
for d in DOM:res['levels'][f'{d}/QSC']=lvl(q,d)
for arm in ['RF-random','RF-uncertainty','SGD-random','SGD-uncertainty']:
    cn=cells(newm,arm);co=cells(oldm,arm);qm=cells(newm,'QSC') if any(k[3]=='QSC' for k in newm) else q
    for d in DOM:
        res['matched'][f'{d}/{arm}']=dict(new=lvl(cn,d)['macro_f1'],old=lvl(co,d)['macro_f1'],new_minus_qsc=interval([100*(cn[(d,s)]['macro_f1']-q[(d,s)]['macro_f1']) for s in SEEDS]))
json.dump(res,open(H/'summary_p0.json','w'),indent=1)
f=lambda x:f'{100*x:.2f}'
print('LEVELS (macroF1 %, FG, FD, OGrant, supervision)')
for k,v in res['levels'].items():print(k,f(v['macro_f1']),'%.1f %.1f %.0f %.0f'%(v['false_grants'],v['false_denials'],v['over_grant'],v['supervision_used']))
print('\nRF/SGD - QSC macroF1 pp [CI]')
for k,v in res['vs_qsc'].items():print(k,'%+.2f [%+.2f,%+.2f]'%(v['mean'],v['ci_low'],v['ci_high']))
print('\nnew-old');
for k,v in res['old_vs_new'].items():print(k,'%+.2f [%+.2f,%+.2f]'%(v['mean'],v['ci_low'],v['ci_high']))
print('\nmatched new-QSC pp (old level -> new level)')
for k,v in res['matched'].items():n=v['new_minus_qsc'];print(k,'%+.2f [%+.2f,%+.2f] old %s new %s'%(n['mean'],n['ci_low'],n['ci_high'],f(v['old']),f(v['new'])))
