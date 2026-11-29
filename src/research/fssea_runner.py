"""Reproducible FS-SEA* author pipeline with audited platform plumbing."""
import hashlib
import json
import os
from pathlib import Path
import sys

from .baselines import ROOT,JAVA,run_process,require_success,verify_acl_csv
from .author_runners import compile_native

BASE=ROOT/'vendor/research/fssea/FS-SEA-Software-Release-02-26-19/algorithms'


def compile_fs():
    target=ROOT/'.research-runtime/classes/fssea';target.mkdir(parents=True,exist_ok=True)
    bridge=ROOT/'experiments/java/ResearchFsBridge.java'
    marker=target/'cfggpmining/research/ResearchFsBridge.class'
    jars=sorted((BASE/'lib').glob('*.jar'));cp=os.pathsep.join(map(str,[target,*jars]))
    if marker.exists() and marker.stat().st_mtime>=max(bridge.stat().st_mtime,Path(__file__).stat().st_mtime):return cp
    originals=list((BASE/'src/main').rglob('*.java'))+list((BASE/'src/GrammarGenerator/src').rglob('*.java'))
    compat=ROOT/'.research-runtime/fssea_compat';sources=[];changes=[]
    for p in originals:
        before=p.read_text();after=before
        if p.name=='PolicyMining.java':
            after=after.replace('else writer.write("FINAL SANITY CHECK: " + finalSanityCheck',
                                'else writer.write("FINAL SANITY CHECK: " + sanityCheck(config.getMinedRules(), config)')
            after=after.replace('Random random = new Random();','Random random = new Random(Long.parseLong(System.getProperty("research.seed")));')
            after=after.replace('"./../GrammarGenerator/input_features"','System.getProperty("research.features") + "/"')
            after=after.replace('"./../../../sample-dataset/input_features"','System.getProperty("research.features") + "/"')
            old='command("C:\\\\Users\\\\Thang\\\\Miniconda3\\\\python.exe", "complex_net_training.py",\n                                    currentPolicyName, currentPolicyName.substring(0, currentPolicyName.length() - 2), grammarInputFeaturesPath, evolAlgoFeaturesPath);'
            new='command(System.getProperty("research.python"), "complex_net_training.py", "-i", System.getProperty("research.data"), currentPolicyName, "research_1", grammarInputFeaturesPath, evolAlgoFeaturesPath);'
            if old not in after:raise RuntimeError('FS-SEA platform patch target changed; refusing guess')
            after=after.replace(old,new)
            after=after.replace('new File("./../FeatureSelection/")','new File(System.getProperty("research.fsdir"))')
            after=after.replace('".\\\\GrammarGenerator\\\\config\\\\"','System.getProperty("research.grammarconf")')
            # Remove target rules after the ACL is generated; comparison inputs
            # are empty too. This has no effect on the evolution's fitness.
            after=after.replace('config.setInputUPList(new ArrayList<Triple<String, String, String>>(config.getUPList()));',
                                'config.setInputUPList(new ArrayList<Triple<String, String, String>>(config.getUPList()));\n        config.getRuleModel().clear();')
            after=after.replace('// write to output file','cfggpmining.research.ResearchFsBridge.export(config);\n        // write to output file')
        out=compat/p.relative_to(BASE/'src');out.parent.mkdir(parents=True,exist_ok=True);out.write_text(after);sources.append(out)
        if before!=after:changes.append(dict(file=str(p.relative_to(ROOT)),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                derived_sha256=hashlib.sha256(after.encode()).hexdigest(),reason='seed, missing reporting variable, platform paths, export instrumentation and target-rule isolation'))
    (compat/'compatibility.json').write_text(json.dumps(changes,indent=2)+'\n')
    args=target/'sources.args';args.write_text('\n'.join('"'+str(p)+'"' for p in [*sources,bridge])+'\n')
    result=run_process([JAVA/'javac','-encoding','UTF-8','-cp',os.pathsep.join(map(str,jars)),'-d',target,'@'+str(args)],target/'compile',timeout=180)
    if result['status']!='completed':raise RuntimeError(f'FS-SEA compile failed; see {target}/compile/stderr.txt')
    return cp


def run_fssea(ds,spec,folder,canonical,e,truth):
    import torch
    data=folder/'learning/research_1/research_1_0';data.mkdir(parents=True,exist_ok=True)
    cfg=folder/'generator.conf';cfg.write_text((BASE/'src/ReBACDataGenerator/config/syn_rebac.conf').read_text())
    generation=run_process([JAVA/'java','-XX:ActiveProcessorCount=1','-Xmx12g','-cp',compile_native('fslearning'),
        'ResearchFsLearningBridge',canonical,str(data)+'/', 'research_1_0',cfg],folder/'generator',timeout=spec['timeout_seconds'])
    require_success(generation,'FS-SEA feature data generation')
    label_audit=verify_acl_csv(data/'research_1_0_acList.csv',e,truth)
    fsdir=folder/'feature_selection';fsdir.mkdir(exist_ok=True)
    for p in (BASE/'src/FeatureSelection').glob('*.py'):
        text=p.read_text()
        if p.name=='complex_net_training.py':
            text=text.replace('run_first_training(sys.argv[2], sys.argv[3], sys.argv[4])',
                              'run_first_training(sys.argv[2], sys.argv[3], int(sys.argv[4]))')
            text=text.replace("print(policy_names[i] + ': ' + str(running_times[i]) + ' seconds')",
                              "print(policy_name + ': ' + str(running_times[i]) + ' seconds')")
            text=text.replace('import torch\n','import torch\nimport os\ntorch.manual_seed(int(os.environ.get("RESEARCH_SEED", "0")))\n')
        (fsdir/p.name).write_text(text)
    (fsdir/'compatibility.json').write_text(json.dumps(dict(changes=['CLI number-of-policies cast',
        'empty hardcoded display-name list replaced in final timing print','torch seed injection'],
        originals={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (BASE/'src/FeatureSelection').glob('*.py')}),indent=2)+'\n')
    for prefix in ['output/research_1','output/ReBACMiner/research_1','output/output-useful-features/research_1',
                   'iteration-running-time/research_1']:(fsdir/prefix).mkdir(parents=True,exist_ok=True)
    (fsdir/'iteration-running-time/research_1/research_1_0.txt').write_text('0')
    launcher=folder/'fs_launcher.py'
    launcher.write_text(f'import numpy as np, torch, runpy, sys\nnp.random.seed({spec["seed"]})\ntorch.manual_seed({spec["seed"]})\ntorch.set_num_threads(1)\n'+
        f'sys.path.insert(0,{str(fsdir)!r})\nsys.argv=["complex_net_training.py","-n",{str(folder/"learning")+"/"!r},"research_1","1"]\n'+
        f'runpy.run_path({str(fsdir/"complex_net_training.py")!r},run_name="__main__")\n')
    features=run_process([sys.executable,launcher],folder/'features',cwd=fsdir,timeout=spec['timeout_seconds'])
    require_success(features,'FS-SEA feature selection')
    selected=fsdir/'output/output-useful-features/research_1/research_1_0.input_features'
    cp=compile_fs();grammar=folder/'grammar.bnf'
    gcfg=folder/'grammar.conf';gcfg.write_text((BASE/'src/GrammarGenerator/config/syn_grammar.conf').read_text())
    grammar_process=run_process([JAVA/'java','-XX:ActiveProcessorCount=1','-Xmx12g','-cp',cp,
        'cfggpmining.research.ResearchFsBridge','grammar',canonical,selected,grammar,gcfg],folder/'grammar',timeout=spec['timeout_seconds'])
    require_success(grammar_process,'FS-SEA grammar')
    ecfg=folder/'evolution.conf';ecfg.write_text((BASE/'config/syn.conf').read_text())
    empty=folder/'no_reference.rules';empty.write_text('')
    # Iteration output is the same declared feature file used by the first pass.
    fdir=folder/'selected_features';fdir.mkdir(exist_ok=True)
    import shutil
    shutil.copyfile(selected,fdir/'research_1_0.input_features')
    shutil.copyfile(selected,fsdir/'output/ReBACMiner/research_1/research_1_0.input_features')
    process=run_process([JAVA/'java','-XX:ActiveProcessorCount=1','-Xms8g','-Xmx12g',f'-Dresearch.seed={spec["seed"]}',
        f'-Dresearch.python={sys.executable}',f'-Dresearch.data={folder}/learning/',f'-Dresearch.features={fdir}',
        f'-Dresearch.fsdir={fsdir}',f'-Dresearch.grammarconf={gcfg}',f'-Dresearch.export={folder}',
        '-cp',cp,'cfggpmining.research.ResearchFsBridge','mine',canonical,ecfg,grammar,fdir/'research_1_0.input_features',
        empty,folder,data/'research_1_0_minedACList.csv'],folder/'evolution',timeout=spec['timeout_seconds'])
    require_success(process,'FS-SEA evolution')
    return dict(feature_generation_process=generation,feature_selection_process=features,grammar_process=grammar_process,
                evolution_process=process,feature_preparation_seconds=generation['wall_seconds'],
                feature_selection_seconds=features['wall_seconds'],grammar_seconds=grammar_process['wall_seconds'],
                mining_seconds=process['wall_seconds'],implementation_variant='FS-SEA_star',
                generator_note='FS-SEA author CSV generator with released bounds (resource extra distance 2)',
                torch_version=torch.__version__,feature_label_audit=label_audit,**json.loads((folder/'author_wsc.json').read_text()))
