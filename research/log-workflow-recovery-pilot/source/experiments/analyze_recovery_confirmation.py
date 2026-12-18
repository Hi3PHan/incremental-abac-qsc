"""Prespecified paired confirmation summaries; no configuration selection."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import statistics

from run_recovery_study import write_csv,write_json,DATASETS,CONFIRM
from src.incremental.survival import discrete_survival,cluster_rmst,quantile

R="efficient_simplified_generalize"
RC="efficient_simplified_generalize_compact"
METRICS=("heldout_recovery_rate","target_coverage_macro","final_policy_wsc","review_precision","total_reviewed")


def read_csv(p):
    with p.open() as f:return list(csv.DictReader(f))


def mean_ci(values):
    values=[v for v in values if v is not None]
    if not values:return dict(mean=None,sd=None,ci_low=None,ci_high=None,n_seeds=0)
    rng=random.Random(271828)
    sample=[statistics.mean(rng.choices(values,k=len(values))) for _ in range(4000)]
    return dict(mean=statistics.mean(values),sd=statistics.stdev(values) if len(values)>1 else None,
                ci_low=quantile(sample,.025),ci_high=quantile(sample,.975),n_seeds=len(values))


def analyze(output):
    frozen=json.loads((output/"frozen_protocol.json").read_text())
    rows=[json.loads(p.read_text()) for p in (output/"runs/confirmation"/frozen["source_sha256"][:12]).glob("*/summary.json")]
    assert len(rows)==450,("complete frozen matrix required",len(rows))
    expected={(ds,st,s,m) for ds in DATASETS for st in frozen["strategies"] for s in CONFIRM for m in frozen["methods"]}
    indexed={(r['dataset'],r['strategy'],r['seed'],r['method']):r for r in rows}
    assert set(indexed)==expected and len(indexed)==len(rows)
    groups=[];pairs=[];bayesian_inputs=[];survival=[];rmst=[]
    for ds in DATASETS:
        for strategy in [*frozen["strategies"],"equal_strategy_average"]:
            strategies=frozen["strategies"] if strategy=="equal_strategy_average" else [strategy]
            def balanced(method,metric,seed):
                v=[indexed[ds,st,seed,method][metric] for st in strategies]
                return statistics.mean(v) if all(x is not None for x in v) else None
            values={method:{metric:[balanced(method,metric,seed)
                                   for seed in CONFIRM] for metric in METRICS} for method in frozen["methods"]}
            for method,metrics in values.items():
                for metric,v in metrics.items():
                    groups.append(dict(dataset=ds,strategy=strategy,method=method,metric=metric,**mean_ci(v)))
            for method in [R,RC]:
                for comparator in ["selected","baseline","union"]:
                    for metric in METRICS:
                        delta=[a-b for a,b in zip(values[method][metric],values[comparator][metric]) if a is not None and b is not None]
                        pairs.append(dict(dataset=ds,strategy=strategy,method=method,comparator=comparator,metric=metric,
                            positive=sum(v>0 for v in delta),negative=sum(v<0 for v in delta),zero=sum(v==0 for v in delta),**mean_ci(delta)))
            if strategy=="equal_strategy_average":
                for metric in ("heldout_recovery_rate","target_coverage_macro","final_policy_wsc"):
                    raw_a=values["selected"][metric];raw_b=values[RC][metric]
                    eligible=[i for i in range(len(CONFIRM)) if raw_a[i] is not None and raw_b[i] is not None]
                    a=[raw_a[i] for i in eligible];b=[raw_b[i] for i in eligible]
                    gain=[x-y for x,y in zip(b,a)] if metric!="final_policy_wsc" else [(x-y)/x for x,y in zip(a,b)]
                    bayesian_inputs.append(dict(dataset=ds,metric=metric,seeds=[CONFIRM[i] for i in eligible],gains=gain,
                                               rope=0.05,units="request seed conditional on this fixed policy domain; average strategies within seed"))
        observations={}
        for st in frozen["strategies"]:
            for method in frozen["methods"]:
                obs=[]
                for seed in CONFIRM:
                    for t in read_csv(output/indexed[ds,st,seed,method]["folder"]/"targets.csv"):
                        obs.append(dict(seed=seed,duration=int(t["duration"]),event=int(t["event"]),followup=int(t["followup"])))
                observations[st,method]=obs
            followups=[o["followup"] for method in frozen["methods"] for o in observations[st,method]]
            if not followups:
                rmst.extend(dict(dataset=ds,strategy=st,method=method,status="no observable targets") for method in frozen["methods"])
                continue
            horizon=min(followups)
            for method in frozen["methods"]:
                obs=observations[st,method]
                rmst.append(dict(dataset=ds,strategy=st,method=method,**cluster_rmst(obs,horizon,2000)))
                survival.extend(dict(dataset=ds,strategy=st,method=method,horizon=horizon,**r) for r in discrete_survival(obs,horizon))
    target=output/"confirmation_analysis";target.mkdir(exist_ok=True)
    write_csv(target/"summary.csv",groups);write_csv(target/"paired_differences.csv",pairs)
    write_csv(target/"survival.csv",survival);write_csv(target/"rmst.csv",rmst)
    write_json(target/"bayesian_inputs.json",bayesian_inputs)
    write_json(target/"manifest.json",dict(source_sha256=frozen["source_sha256"],script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        completed_runs=450,paired_bootstrap_draws=4000,rmst_cluster_draws=2000,random_state=271828,
        meaning="per-dataset conditional request-stream inference; not independent policy domains; report all strata"))
    return target


def bayesian(target):
    import numpy as np
    from baycomp import SignedRankTest
    rows=[]
    for spec in json.loads((target/"bayesian_inputs.json").read_text()):
        gains=np.asarray(spec["gains"],dtype=float)
        if len(gains)<2:continue
        posterior=SignedRankTest(np.zeros(len(gains)),gains,rope=spec["rope"],prior=.5,
                                 nsamples=50000,random_state=271828)
        dominant=posterior.probs();mass=posterior.sample.mean(axis=0)
        rows.append(dict(dataset=spec["dataset"],metric=spec["metric"],rope=spec["rope"],
            p_worse_region_dominant=float(dominant[0]),p_rope_region_dominant=float(dominant[1]),
            p_better_region_dominant=float(dominant[2]),mean_mass_worse=float(mass[0]),
            mean_mass_rope=float(mass[1]),mean_mass_better=float(mass[2])))
    assert SignedRankTest.probs(np.zeros(10),np.ones(10),rope=.05,random_state=1)[2]>.99
    assert SignedRankTest.probs(np.zeros(10),np.zeros(10),rope=.05,random_state=1)==(0.,1.,0.)
    write_csv(target/"bayesian_signed_rank.csv",rows)
    write_json(target/"bayesian_manifest.json",dict(packages={p:importlib.metadata.version(p) for p in ('baycomp','numpy','scipy')},
        samples=50000,prior_strength=.5,prior_location=0,random_state=271828,
        mean_mass="expected posterior region mass",dominance="probability a region has the largest mass",
        reference="https://www.jmlr.org/papers/v18/16-305.html",implementation="https://github.com/janezd/baycomp"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bayesian',action='store_true');a=p.parse_args()
    target=analyze(a.output.resolve())
    if a.bayesian:bayesian(target)
    print(target)
