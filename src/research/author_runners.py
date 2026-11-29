"""Adapters to actual author implementations; compatibility edits are audited."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

from .baselines import ROOT,JAVA,compile_bridge,run_process,author_permissions,require_success,verify_acl_csv
from .evaluate import metrics
from .io import abac_text,rule_json,rule_from_json
from .model import Atom,Rule
from .parser import parse
from .protocol import sample_bits


def compile_native(kind):
    if kind=='greedy':base=ROOT/'vendor/research/oral_greedy/ReBAC-Miner-Software-Release-06-28/greedy-algorithm'
    elif kind=='dtrm':base=ROOT/'vendor/research/dtrm/algorithms/improve-policy'
    elif kind=='logs':base=ROOT/'vendor/research/abac_xu2014_logs/ABACMiningFromLogs'
    elif kind=='learning':base=ROOT/'vendor/research/dtrm/algorithms/learning-data-generator'
    elif kind=='fslearning':base=ROOT/'vendor/research/fssea/FS-SEA-Software-Release-02-26-19/algorithms/src/ReBACDataGenerator'
    else:raise ValueError(kind)
    target=ROOT/'.research-runtime/classes'/kind
    bridge=ROOT/'experiments/java'/('ResearchLogBridge.java' if kind=='logs' else 'ResearchLearningBridge.java' if kind=='learning'
        else 'ResearchFsLearningBridge.java' if kind=='fslearning' else 'ResearchNativeBridge.java')
    jars=list(base.rglob('*.jar'));cp=os.pathsep.join(map(str,[target,*jars]))
    if kind=='fslearning':
        jars=list((ROOT/'vendor/research/fssea/FS-SEA-Software-Release-02-26-19/algorithms/lib').glob('*.jar'))
        cp=os.pathsep.join(map(str,[target,*jars]))
    marker=target/(bridge.stem+'.class')
    helper=ROOT/'experiments/java/ResearchFlatExport.java'
    if marker.exists() and marker.stat().st_mtime>=max(bridge.stat().st_mtime,helper.stat().st_mtime if kind=='logs' else 0):return cp
    target.mkdir(parents=True,exist_ok=True)
    sources=sorted((base/'src').rglob('*.java'))
    if kind=='logs':
        sources=[p for p in sources if p.parent.name in {'algo','util'}]
        sources.append(helper)
        (target/'compile_scope.json').write_text(json.dumps(dict(included_packages=['edu.dar.algo','edu.dar.util'],
            excluded='unrelated broken topicmodel/unused.java release fragment'),indent=2)+'\n')
    if kind=='greedy':
        compat=ROOT/'.research-runtime/greedy_compat';changes=[];new_sources=[]
        for p in sources:
            before=p.read_text();after=before
            if p.name=='ReBACMiner.java':
                after=after.replace('sanityCheck(finalPolicy.getFirst(), config)', 'sanityCheck(outputRules, config)')
                after=after.replace('writer.write("!!!!!!!!!!!!!!!!', 'outputWrite.write("!!!!!!!!!!!!!!!!')
                after=after.replace('else writer.write("FINAL SANITY CHECK:', 'else outputWrite.write("FINAL SANITY CHECK:')
            target_source=compat/p.relative_to(base/'src');target_source.parent.mkdir(parents=True,exist_ok=True)
            target_source.write_text(after);new_sources.append(target_source)
            if before!=after:changes.append(dict(file=str(p.relative_to(ROOT)),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                derived_sha256=hashlib.sha256(after.encode()).hexdigest(),reason='undefined reporting variables in released source; no selection/evaluation logic changed'))
        sources=new_sources
        (compat/'compatibility.json').write_text(json.dumps(changes,indent=2)+'\n')
    args=target/'sources.args';args.write_text('\n'.join('"'+str(p)+'"' for p in [*sources,bridge])+'\n')
    proc=run_process([JAVA/'javac','-encoding','UTF-8','-cp',os.pathsep.join(map(str,jars)),
                      '-d',target,'@'+str(args)],target/'compile',timeout=180)
    if proc['status']!='completed':raise RuntimeError(f'{kind} compile failed: {target}/compile/stderr.txt')
    return cp


def native_config(folder):
    template=ROOT/'vendor/research/dtrm/algorithms/improve-policy/configs/pm.conf'
    path=folder/'native.conf';path.write_bytes(template.read_bytes());return path


def dtrm(ds,spec,folder,canonical,e,truth):
    data=folder/'learning/research_1/research_1_0';data.mkdir(parents=True,exist_ok=True)
    generator_cfg=folder/'generator.conf'
    template=(ROOT/'vendor/research/dtrm/algorithms/learning-data-generator/configs/pm_rebac.conf').read_text()
    generator_cfg.write_text(template)
    cp=compile_native('learning')
    generation=run_process([JAVA/'java','-XX:ActiveProcessorCount=1','-Xmx12g','-cp',cp,'ResearchLearningBridge',canonical,
                            str(data)+'/', 'research_1_0',generator_cfg],folder/'generator',timeout=spec['timeout_seconds'])
    require_success(generation,'DTRM feature generator')
    label_audit=verify_acl_csv(data/'research_1_0_acList.csv',e,truth)
    original=ROOT/'vendor/research/dtrm/algorithms/DTRM'
    compat=ROOT/'.research-runtime/dtrm_compat';compat.mkdir(parents=True,exist_ok=True)
    changes=[]
    for p in original.glob('*.py'):
        before=p.read_text();after=before.replace('from sklearn.tree.export import export_text','from sklearn.tree import export_text')
        (compat/p.name).write_text(after)
        if before!=after:changes.append(dict(file=str(p.relative_to(ROOT)),before_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                           after_sha256=hashlib.sha256(after.encode()).hexdigest(),reason='public sklearn export_text import relocated'))
    shutil.copyfile(ROOT/'vendor/research/dtrm/LICENSE.txt',compat/'LICENSE.txt')
    (compat/'compatibility.json').write_text(json.dumps(changes,indent=2)+'\n')
    learned=folder/'learned';learned.mkdir(exist_ok=True);log=folder/'tree_logs';log.mkdir(exist_ok=True)
    cfg=folder/'tree.conf'
    cfg.write_text(f'policy_name=research_1\nnum_policies=1\ndata_path={folder}/learning/\nmining_with_negation=False\n'
                   f'scoring_metric=entropy\nlog_path={log}/\noutput_path={learned}/\n')
    launcher=folder/'tree_launcher.py'
    launcher.write_text('import numpy as np, runpy, sys\n'+f'np.random.seed({spec["seed"]})\n'+
                        f'sys.path.insert(0,{str(compat)!r})\nsys.argv=["main.py",{str(cfg)!r}]\n'+
                        f'runpy.run_path({str(compat/"main.py")!r},run_name="__main__")\n')
    learning=run_process([sys.executable,launcher],folder/'tree',timeout=spec['timeout_seconds'])
    require_success(learning,'DTRM decision tree')
    learned_rules=learned/'research_1_0.rules'
    if not learned_rules.exists():raise RuntimeError('DTRM produced no rule artifact')
    cp=compile_native('dtrm')
    mining=run_process([JAVA/'java','-XX:ActiveProcessorCount=1','-Xmx12g','-cp',cp,'ResearchNativeBridge',
        'dtrm',canonical,folder/'rules.txt',folder/'permissions.tsv',folder/'timing.json',native_config(folder),learned_rules],
        folder/'improve',timeout=spec['timeout_seconds'])
    require_success(mining,'DTRM improve')
    return dict(feature_generation_process=generation,tree_process=learning,improve_process=mining,
                feature_preparation_seconds=generation['wall_seconds'],tree_seconds=learning['wall_seconds'],
                **json.loads((folder/'timing.json').read_text()),compatibility_changes=changes,feature_label_audit=label_audit)


def run_author(ds,spec,folder,e,truth):
    method=spec['method'];canonical=ROOT/'outputs/research/source_validation'/spec['dataset']/('canonical.abac' if ds.catalogue.language=='ABAC' else 'canonical.abac_txt')
    timings={};out=folder/'rules.txt';permissions=folder/'permissions.tsv'
    if method=='author_xu':
        rows,process=author_permissions(canonical,'ABAC',folder/'author',mine=True,timeout=spec['timeout_seconds'])
        out=folder/'author/rules.txt';permissions=folder/'author/permissions.tsv'
        timings=dict(author_process=process,**json.loads(Path(str(permissions)+'.timing.json').read_text()))
    elif method=='author_xu_logs':
        if spec['track']!='incomplete_logs':raise ValueError('log author baseline belongs to incomplete_logs track')
        positive=sample_bits(truth,spec['completeness'],spec['seed'])
        from .evaluate import positions
        seed_rules=[]
        for i in positions(positive):
            s,r,a=e.permission(i)
            seed_rules.append(Rule((Atom('subject','uid','in',(s,)),Atom('resource','rid','in',(r,))),frozenset({a})))
        canonical=folder/'observed_only.abac'
        canonical.write_text('\n'.join('rule(observed_'+str(i)+'; '+line[5:] if line.startswith('rule(') else line
            for i,line in enumerate(abac_text(ds.catalogue,seed_rules).splitlines()))+'\n')
        cp=compile_native('logs')
        process=run_process([JAVA/'java','-XX:ActiveProcessorCount=1','-Xmx12g','-cp',cp,'ResearchLogBridge',canonical,
                            out,permissions,folder/'timing.json'],folder/'author',timeout=spec['timeout_seconds'])
        require_success(process,'Xu 2014 log baseline')
        timings=dict(author_process=process,**json.loads((folder/'timing.json').read_text()),
                     log_frequency_model='uniform_one_observation_per_distinct_permission',quality_metric='Q_RELATIVE_TO_COVERED')
    elif method=='author_greedy':
        cp=compile_native('greedy')
        process=run_process([JAVA/'java','-XX:ActiveProcessorCount=1','-Xmx12g','-cp',cp,'ResearchNativeBridge','greedy',
            canonical,out,permissions,folder/'timing.json',native_config(folder)],folder/'author',timeout=spec['timeout_seconds'])
        require_success(process,'ORAL greedy author baseline')
        timings=dict(author_process=process,**json.loads((folder/'timing.json').read_text()))
    elif method=='author_dtrm':timings=dtrm(ds,spec,folder,canonical,e,truth)
    elif method=='author_fssea':
        from .fssea_runner import run_fssea
        timings=run_fssea(ds,spec,folder,canonical,e,truth)
    else:raise ValueError(method)
    rows=[tuple(line.split('\t')) for line in permissions.read_text().splitlines()]
    pred=e.permission_bits(rows)
    base=canonical.read_text()
    metadata='\n'.join(line for line in base.splitlines() if not line.strip().startswith('rule('))
    learned=folder/'learned_policy.abac';learned.write_text(metadata+'\n'+out.read_text())
    parsed=parse(learned)
    native_json=Path(str(out)+'.native.json')
    if native_json.exists():
        native=tuple(rule_from_json(row) for row in json.loads(native_json.read_text()))
        rules=tuple(Rule(tuple(sorted(r.atoms,key=lambda a:a.key)),r.actions,r.language) for r in native)
        timings['text_export_matches_native_semantics']=e.policy(parsed.reference_rules)==e.policy(rules)
        timings['rule_export']='lossless_native_json_with_original_text_retained'
    else:rules=parsed.reference_rules
    if e.policy(rules)!=pred:raise ValueError('mined author rule evaluator disagreement')
    wsc=sum(r.wsc for r in rules)
    if 'author_wsc' in timings and timings['author_wsc']!=wsc:raise ValueError('WSC disagrees with native author rule measure')
    (folder/'rules.json').write_text(json.dumps([rule_json(r) for r in rules],indent=2)+'\n')
    heldout=None
    if method=='author_xu_logs':
        heldout=metrics(pred,truth,domain=e.all_bits & ~positive)
    return dict(metrics(pred,truth),status='completed',heldout=heldout,
                rule_jaccard=len({r.key for r in rules}&{r.key for r in ds.reference_rules})/
                    len({r.key for r in rules}|{r.key for r in ds.reference_rules}) if rules or ds.reference_rules else 1.,
                wsc=wsc,reference_wsc=sum(r.wsc for r in ds.reference_rules),
                wsc_ratio=wsc/sum(r.wsc for r in ds.reference_rules),rule_count=len(rules),
                per_rule_wsc=[r.wsc for r in rules],identity_rule_count=sum(r.uses_identity for r in rules),
                implementation='author_code_with_recorded_runtime_adapter',language=ds.catalogue.language,**timings)
