"""Paired timing, separate profiling and traced memory for the frozen algorithms."""
import argparse
from dataclasses import asdict
import cProfile
import json
import math
from pathlib import Path
import pstats
import random
import statistics
import tracemalloc
import os
import platform
from datetime import datetime,timezone

from run_recovery_study import Study,manifest,study_config,stable_hash,write_json,write_csv,sha_file,serial,DATASETS
from src.incremental.pipeline import IncrementalExperiment
from src.incremental.replay import ReplayScenario


VARIANTS={"selected_local":("selected","local"),
          "slow_local":("simplified_generalize_compact","local"),
          "fast_local":("efficient_simplified_generalize_compact","local"),
          "fast_global":("efficient_simplified_generalize_compact","global_recompute")}
CORE=("preparation_seconds","triage_seconds","mining_seconds","scoring_seconds","review_seconds","compaction_seconds")


def quantile(values,q):
    a=sorted(values);x=(len(a)-1)*q;i=int(x)
    return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(x-i)


def timing(output,seeds,repetitions):
    m=manifest(output);study=Study(output,m)
    specs=[]
    for ds in DATASETS:
        for seed in seeds:
            for name,(method,maintenance) in VARIANTS.items():
                specs.append(dict(stage="warmup",dataset=ds,seed=seed,method=method,maintenance=maintenance,repetition=-1))
            for rep in range(repetitions):
                names=list(VARIANTS)
                random.Random(271828+seed*31+rep).shuffle(names)
                for name in names:
                    method,maintenance=VARIANTS[name]
                    specs.append(dict(stage="timing",dataset=ds,seed=seed,method=method,maintenance=maintenance,repetition=rep))
    plan=output/"performance"/"timing_plan.json"
    cpuinfo=Path('/proc/cpuinfo')
    model=next((line.split(':',1)[1].strip() for line in cpuinfo.read_text().splitlines() if line.startswith('model name')),'unknown') if cpuinfo.exists() else platform.processor()
    write_json(plan,dict(source_sha256=m["source_sha256"],configured_before_execution=True,seeds=seeds,
                         started_utc=datetime.now(timezone.utc).isoformat(),cpu_model=model,logical_cpus=os.cpu_count(),platform=platform.platform(),
                         repetitions=repetitions,variants=VARIANTS,specifications=specs,
                         measurement="init+processing+evaluation/wrapup; exclude tape and artifact serialization",
                         repeat_units="seven technical repetitions nested in five request seeds; no new policy domains"))
    rows=[];policies={}
    for spec in specs:
        r=study.run(**spec,diagnostics=False)
        if r.get("status")!="completed":
            raise RuntimeError(f"timing matrix incomplete: {r}")
        key=(r["dataset"],r["seed"])
        if r["method"]!="selected":
            current=json.loads((output/r["folder"]/"batch_policies.json").read_text())
            if key in policies:assert current==policies[key],("non-equivalent timing algorithms",key,r["method"])
            else:policies[key]=current
        if spec["stage"]=="timing":rows.append(r)
    analyze_timing(output,rows,seeds,repetitions,m["source_sha256"])


def analyze_timing(output,rows,seeds,repetitions,source):
    groups={}
    for ds in DATASETS:
        for name,(method,maintenance) in VARIANTS.items():
            group=[r for r in rows if r["dataset"]==ds and r["method"]==method and r["maintenance"]==maintenance]
            assert len(group)==len(seeds)*repetitions
            groups[ds,name]={seed:sorted([r for r in group if r["seed"]==seed],key=lambda r:r["repetition"]) for seed in seeds}
    summary=[];comparisons=[]
    def value(row,metric):return row["wall_seconds"] if metric=="end_to_end" else sum(row[k] for k in CORE)
    for ds in DATASETS:
        for metric in ("end_to_end","core_processing"):
            for name in VARIANTS:
                points=[statistics.median(value(r,metric) for r in groups[ds,name][seed]) for seed in seeds]
                summary.append(dict(dataset=ds,variant=name,metric=metric,median_seed_median_seconds=statistics.median(points),
                                    request_seeds=len(seeds),technical_repetitions=repetitions))
            for numerator,denominator in (("slow_local","fast_local"),("selected_local","fast_local"),("fast_global","fast_local")):
                point=math.exp(statistics.mean(math.log(statistics.median(value(r,metric) for r in groups[ds,numerator][seed])/
                    statistics.median(value(r,metric) for r in groups[ds,denominator][seed])) for seed in seeds))
                rng=random.Random(271828);samples=[]
                for _ in range(2000):
                    ratios=[]
                    for seed in rng.choices(seeds,k=len(seeds)):
                        indices=rng.choices(range(repetitions),k=repetitions)
                        a=statistics.median(value(groups[ds,numerator][seed][i],metric) for i in indices)
                        b=statistics.median(value(groups[ds,denominator][seed][i],metric) for i in indices)
                        ratios.append(math.log(a/b))
                    samples.append(math.exp(statistics.mean(ratios)))
                comparisons.append(dict(dataset=ds,metric=metric,numerator=numerator,denominator=denominator,
                    geometric_mean_speed_ratio=point,ci_low=quantile(samples,.025),ci_high=quantile(samples,.975)))
    target=output/"performance";target.mkdir(exist_ok=True)
    write_csv(target/"timing_summary.csv",summary);write_csv(target/"timing_comparisons.csv",comparisons)
    write_json(target/"timing_audit.json",dict(status="passed",source_sha256=source,measured_runs=len(rows),
        all_recovery_algorithm_batch_policies_equal=True,nested_paired_bootstrap_draws=2000,
        controls="selected has different scientific behavior; slow/fast local/global recovery variants are semantically identical"))


def diagnostic_profile(output,mode):
    m=manifest(output);study=Study(output,m)
    refs=[json.loads(p.read_text()) for p in (output/"runs/dev").glob("*/*/summary.json")]
    for ds in DATASETS:
        for name in ("selected_local","slow_local","fast_local"):
            method,_=VARIANTS[name];source,tape,meta=study.base.source(ds,301,960,2,"tail")
            config=study_config(ds,method,False)
            if mode=="memory":tracemalloc.start()
            e=IncrementalExperiment(ReplayScenario(source,tape,120),config)
            if mode=="profile":
                prof=cProfile.Profile();result=prof.runcall(e.run)
            else:
                result=e.run();_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            reference=next(r for r in refs if r["dataset"]==ds and r["seed"]==301 and r["strategy"]=="tail"
                           and r["method"]==method.removeprefix("efficient_"))
            current=json.loads(json.dumps([[asdict(r) for r in p] for p in result.policy_snapshots],default=serial))
            assert current==json.loads((output/reference["folder"]/"batch_policies.json").read_text())
            target=output/"performance"/mode/m["source_sha256"][:12]/ds/name;target.mkdir(parents=True,exist_ok=True)
            detail=dict(source_sha256=m["source_sha256"],script_sha256=sha_file(Path(__file__)),dataset=ds,variant=name,
                seed=301,method=method,request_sha256=meta["request_sha256"],all_batch_policies_equal=True,
                scope="profiling/traced memory only; not a timing observation",pipeline=asdict(config))
            if mode=="profile":
                prof.dump_stats(str(target/"profile.pstats"));functions=[]
                for (file,line,function),(primitive,calls,own,cumulative,callers) in pstats.Stats(prof).stats.items():
                    functions.append(dict(file=file,line=line,function=function,primitive_calls=primitive,calls=calls,
                                          own_seconds=own,cumulative_seconds=cumulative))
                write_csv(target/"functions.csv",sorted(functions,key=lambda r:-r["cumulative_seconds"]))
            else:detail["python_traced_peak_bytes"]=peak
            write_json(target/"manifest.json",detail)
            print(mode,ds,name,"exact output equality",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--mode",choices=["timing","profile","memory"],required=True)
    p.add_argument("--seeds",nargs="+",type=int,default=list(range(301,306)))
    p.add_argument("--repetitions",type=int,default=7)
    args=p.parse_args();out=args.output.resolve()
    if args.mode=="timing":timing(out,args.seeds,args.repetitions)
    else:diagnostic_profile(out,args.mode)
