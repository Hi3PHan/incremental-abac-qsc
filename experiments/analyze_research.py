"""Population-aware summaries and paired bootstrap; retain censored/failed jobs."""
import argparse
from collections import defaultdict,Counter
import csv
import json
from pathlib import Path
import os
import sys
import numpy as np
_mpl_cache=Path(__file__).resolve().parents[1]/'.research-runtime/matplotlib-cache'
_mpl_cache.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(_mpl_cache))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

EVALUATED_STATUSES={'completed','insufficient_supervision'}
GROUP=['code_sha256','cohort','group','family','size_parameter','track','language','backend','variant','criterion','tie_breaker','method','completeness','scenario',
       'path_length','constraint_limit','constraint_extra_distance','negative_fraction','label_noise','top_k','ttl','edge_fraction']
MEASURES=['precision','recall','f1','jaccard','fp','fn','wsc','wsc_ratio','rule_count','identity_rule_count',
          'mining_seconds','feature_seconds','miner_preparation_seconds','worker_wall_seconds',
          'peak_rss_gib','total_algorithm_seconds','total_review_calls','total_review_reused',
          'full_added_recovery','revocation_rate','total_review_repeated','rule_jaccard',
          'heldout_precision','heldout_recall','heldout_f1','heldout_jaccard',
          'mean_batch_f1','mean_pre_review_f1','mean_pre_review_precision','proposal_safe_fraction',
          'input_preparation_seconds','evaluation_seconds','feature_preparation_seconds',
          'feature_selection_seconds','tree_seconds','grammar_seconds','total_index_update_seconds',
          'total_ranking_seconds','total_review_seconds']
MEASURES += ['root_identity_rule_count','path_id_constant_rule_count','tree_fit_seconds',
             'rule_extraction_seconds','negation_seconds','merge_simplify_seconds',
             'node_count','partition_rebuilds','partition_cache_hits','updated_feature_columns']
MEASURES += ['syntactic_similarity_mined_to_reference','syntactic_similarity_reference_to_mined',
             'wsc_ratio_simplified_reference']
MEASURES += ['matrix_preparation_seconds','inheritance_simplification_seconds','constant_deny_partitions']


def bootstrap(groups,iterations=5000,seed=6151):
    """Resample source populations, then sampling/algorithm seeds within them."""
    groups=[np.asarray(v,dtype=float) for v in groups]
    if not groups:return None
    if len(groups)==1 and len(groups[0])==1:return None
    rng=np.random.default_rng(seed)
    if all(np.all(values==groups[0][0]) for values in groups):
        return [float(groups[0][0]),float(groups[0][0])]
    populations=rng.integers(0,len(groups),size=(iterations,len(groups)))
    means=np.empty(populations.shape)
    # Each repeated draw of a population gets its own within-population seed
    # resample. Vectorization keeps the same hierarchical bootstrap estimand.
    for i,values in enumerate(groups):
        mask=populations==i;draws=int(mask.sum())
        selected=rng.integers(0,len(values),size=(draws,len(values)))
        means[mask]=values[selected].mean(axis=1)
    return np.quantile(means.mean(axis=1),[.025,.975]).tolist()


def describe(rows,name):
    populations=defaultdict(list)
    for r in rows:
        value=r.get(name)
        if value is None or not isinstance(value,(float,int)) or not np.isfinite(value):continue
        # One provided population is not ten independent application domains.
        pop=r.get('source_replica')
        populations[pop if pop is not None else 'single_source'].append(value)
    if not populations:return None
    means=np.array([np.mean(values) for values in populations.values()])
    q=np.quantile(means,[.25,.5,.75])
    return dict(source_populations=len(populations),observations=sum(map(len,populations.values())),
        median=float(q[1]),q1=float(q[0]),q3=float(q[2]),iqr=float(q[2]-q[0]),mean=float(means.mean()),
        std=float(means.std(ddof=1)) if len(means)>1 else None,
        bootstrap_95=bootstrap(list(populations.values())),
        seed_std_mean=float(np.mean([np.std(v,ddof=1) for v in populations.values() if len(v)>1]))
                      if any(len(v)>1 for v in populations.values()) else None)


def csv_write(path,rows):
    if not rows:path.write_text('');return
    keys=sorted(set().union(*(row.keys() for row in rows)))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,keys);writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def load_runs(inputs):
    rows=[];inventory=[];seen=set()
    expanded=[]
    for folder in inputs:
        index=folder/'campaign.json'
        if index.exists():
            expanded.extend(folder/s['folder'] for s in json.loads(index.read_text())['shards'])
        else:expanded.append(folder)
    for folder in expanded:
        manifest=folder/'manifest.json'
        if not manifest.exists():continue
        m=json.loads(manifest.read_text());inventory.append(dict(folder=str(folder),planned=m['total_jobs'],code_sha256=m['code_sha256']))
        for spec in m['jobs']:
            if spec['job_id'] in seen:continue
            seen.add(spec['job_id']);path=folder/'jobs'/spec['job_id']/'result.json'
            row=json.loads(path.read_text()) if path.exists() else dict(spec,status='pending')
            row['artifact_folder']=str(path.parent)
            if row.get('process'):
                row['peak_rss_gib']=row['process']['peak_rss_bytes']/1024**3
            if row.get('heldout'):
                for name,value in row['heldout'].items():row['heldout_'+name]=value
            if 'total_mining_seconds' in row:
                batches=json.loads((path.parent/'batches.json').read_text())
                row['total_algorithm_seconds']=sum(b.get('mining_seconds',0)+b.get('feature_seconds',0)+b.get('index_update_seconds',0) for b in batches)
                row['mean_batch_f1']=float(np.mean([b['f1'] for b in batches]))
                row['mean_pre_review_f1']=float(np.mean([b['pre_review']['f1'] for b in batches]))
                row['mean_pre_review_precision']=float(np.mean([b['pre_review']['precision'] for b in batches]))
                audits=[b['pre_review_proposals'] for b in batches if b['pre_review_proposals'].get('proposals',0)]
                row['proposal_safe_fraction']=(sum(a['safe_fraction']*a['proposals'] for a in audits)/sum(a['proposals'] for a in audits)) if audits else None
                # Publish batch-level data, but do not pretend batches are seeds.
            # Large rule/queue payloads remain in immutable per-job artifacts.
            # They are not needed for population statistics across 250k jobs.
            for name in ['per_rule_wsc','ranking_details','review_trace']:
                row.pop(name,None)
            rows.append(row)
    return rows,inventory


def paired(rows):
    method_maps=defaultdict(dict)
    for r in rows:
        if not r['track'].startswith('dynamic'):continue
        key=tuple(r.get(k) for k in ['dataset','track','language','seed','scenario','top_k','ttl','edge_fraction','code_sha256',
                                    'cohort','backend','criterion','tie_breaker',
                                    'path_length','constraint_limit','constraint_extra_distance','sensitivity','negative_fraction','label_noise','completeness'])
        if r['method'] in method_maps[key]:raise ValueError('duplicate dynamic method within one paired input/configuration')
        method_maps[key][r['method']]=r
    effects=[];missing=[]
    contrasts=[('legacy2','incremental'),('recompute','incremental'),('incremental','incremental_ewm'),
               ('incremental_ewm','incremental_feedback'),('incremental_feedback','incremental_reuse'),
               ('incremental_reuse','incremental_compact'),('incremental_ewm','incremental_compact')]
    for key,methods in method_maps.items():
        for before,after in contrasts:
            if before not in methods or after not in methods:continue
            a,b=methods[before],methods[after]
            if a['status'] not in EVALUATED_STATUSES or b['status'] not in EVALUATED_STATUSES:
                missing.append(dict(dataset=key[0],before=before,after=after,a_status=a['status'],b_status=b['status']));continue
            if a['tape_sha256']!=b['tape_sha256']:raise ValueError('paired inputs differ')
            row=dict(dataset=key[0],family=a['family'],group=a['group'],size_parameter=a.get('size_parameter'),
                source_replica=a.get('source_replica'),track=a['track'],language=a.get('language'),seed=a['seed'],scenario=a['scenario'],
                contrast=before+' -> '+after,tape_sha256=a['tape_sha256'])
            for parameter in ['code_sha256','cohort','backend','variant','criterion','tie_breaker']:row[parameter]=a.get(parameter)
            row['after_variant']=b.get('variant')
            for parameter in ['top_k','ttl','edge_fraction','path_length','constraint_limit','constraint_extra_distance','sensitivity','negative_fraction','label_noise','completeness']:row[parameter]=a.get(parameter)
            for measure in ['f1','jaccard','wsc','total_algorithm_seconds','total_review_calls','total_review_reused','total_review_repeated','mean_batch_f1','mean_pre_review_f1','proposal_safe_fraction','full_added_recovery','revocation_rate']:
                if a.get(measure) is not None and b.get(measure) is not None:row[measure+'_difference']=b[measure]-a[measure]
            row['equal_f1']=abs(b['f1']-a['f1'])<1e-12
            if a.get('total_algorithm_seconds') and b.get('total_algorithm_seconds'):
                row['algorithm_speedup']=a['total_algorithm_seconds']/b['total_algorithm_seconds']
            effects.append(row)
    return effects,missing


def paired_backends(rows):
    """Same input/seed and grammar; compare WSC only after exact recovery."""
    groups=defaultdict(dict);effects=[];missing=[]
    key_names=['dataset','track','language','seed','scenario','top_k','ttl','edge_fraction',
               'code_sha256','cohort','path_length','constraint_limit','constraint_extra_distance','sensitivity','negative_fraction',
               'label_noise','completeness','source_sha256']
    for row in rows:
        if row['track'] not in {'full_acl','incomplete_logs','robustness'}:continue
        key=tuple(row.get(k) for k in key_names)
        backend='legacy2_quality' if row.get('ablation')=='legacy_2_plus_2' else row.get('backend',row['method'])
        if backend in groups[key]:raise ValueError('duplicate backend within one paired input/configuration')
        groups[key][backend]=row
    anchors={}
    seed_index=key_names.index('seed')
    def without_seed(key):return key[:seed_index]+key[seed_index+1:]
    for key,arms in groups.items():
        if key[key_names.index('track')]=='full_acl' and 'dtrm' in arms:
            anchors[without_seed(key)]=arms['dtrm']
    for key,arms in groups.items():
        b=arms.get('dtrm')
        if b is None and key[key_names.index('track')]=='full_acl':b=anchors.get(without_seed(key))
        if b is None:continue
        for before in ['bottomup','legacy2_quality','author_xu','author_xu_logs','author_dtrm','author_greedy','author_fssea']:
            if before not in arms:continue
            a=arms[before];identity=dict(zip(key_names,key))
            if a['status'] not in EVALUATED_STATUSES or b['status'] not in EVALUATED_STATUSES:
                missing.append(dict(identity,contrast=before+' -> dtrm',a_status=a['status'],b_status=b['status']));continue
            effect=dict(identity,family=b['family'],group=b['group'],size_parameter=b.get('size_parameter'),
                        source_replica=b.get('source_replica'),contrast=before+' -> dtrm')
            effect.update(deterministic_anchor_seed=b['seed'],deterministic_anchor_reused=a['seed']!=b['seed'])
            effect['cohort']=b.get('cohort')
            exact=all(r.get('fp')==0 and r.get('fn')==0 for r in [a,b])
            effect['both_exact_recovery']=exact
            for metric in ['f1','jaccard','heldout_f1','worker_wall_seconds','peak_rss_gib']:
                if a.get(metric) is not None and b.get(metric) is not None:effect[metric+'_difference']=b[metric]-a[metric]
            if exact:
                for metric in ['wsc','root_identity_rule_count','path_id_constant_rule_count']:
                    if a.get(metric) is not None and b.get(metric) is not None:effect[metric+'_difference']=b[metric]-a[metric]
                if a.get('wsc') and b.get('wsc') is not None:effect['wsc_ratio_dtrm_to_baseline']=b['wsc']/a['wsc']
            if a.get('worker_wall_seconds') and b.get('worker_wall_seconds'):
                effect['worker_wall_speedup']=a['worker_wall_seconds']/b['worker_wall_seconds']
            effects.append(effect)
    return effects,missing


def review_acceptance(summaries,margin=.005):
    """Read the frozen confirmation criterion; zero reviews is not a reduction."""
    results=[]
    for summary in summaries:
        if summary.get('cohort')!='confirmation_supplied_population' or summary['track']!='dynamic_review':continue
        if summary['contrast']!='incremental -> incremental_ewm':continue
        effects=summary['effects']
        quality=effects.get('mean_batch_f1_difference',{}).get('bootstrap_95')
        review=effects.get('total_review_calls_difference',{}).get('bootstrap_95')
        available=quality is not None and review is not None
        noninferior=quality[0]>=-margin if quality is not None else None
        reduced=review[1]<0 if review is not None else None
        results.append(dict({k:v for k,v in summary.items() if k!='effects'},
            margin=margin,quality_difference_95=quality,review_calls_difference_95=review,
            quality_noninferior=noninferior,review_calls_reduced=reduced,
            supports_review_improvement=bool(available and noninferior and reduced),
            status='paired_confirmation_evidence' if available else 'insufficient_paired_evidence',
            limitation='This criterion applies to evaluated pairs; read pending, timeout and missing-pair coverage separately.'))
    return results


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--inputs',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,default=ROOT/'outputs/research/analysis')
    ap.add_argument('--references',type=Path,help='native-simplified ORAL references; independent evaluator only')
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rows,inventory=load_runs(args.inputs)
    if args.references:
        from src.research.reporting import reference_metrics
        for row in rows:
            if row['track']=='full_acl' and row['status']=='completed':row.update(reference_metrics(row,args.references))
    csv_write(args.output/'runs.csv',[{k:v for k,v in r.items() if k not in {'review_trace','ranking_details','process'}} for r in rows])
    grouped=defaultdict(list)
    for r in rows:grouped[tuple(r.get(k) for k in GROUP)].append(r)
    summaries=[]
    for key,items in grouped.items():
        summary=dict(zip(GROUP,key));summary.update(status_counts=dict(Counter(r['status'] for r in items)),planned=len(items))
        completed=[r for r in items if r['status'] in EVALUATED_STATUSES]
        summary['metrics']={k:s for k in MEASURES if (s:=describe(completed,k)) is not None}
        summaries.append(summary)
    effects,missing=paired(rows)
    egroups=defaultdict(list)
    pair_group=['code_sha256','cohort','group','family','size_parameter','track','language','backend','variant','criterion','tie_breaker',
                'scenario','contrast','top_k','ttl','edge_fraction','path_length','constraint_limit','constraint_extra_distance','sensitivity',
                'negative_fraction','label_noise','completeness']
    for e in effects:egroups[tuple(e.get(k) for k in pair_group)].append(e)
    paired_summary=[]
    for key,items in egroups.items():
        entry=dict(zip(pair_group,key));entry['paired_runs']=len(items)
        entry['effects']={k:s for k in items[0] if (k.endswith('_difference') or k=='algorithm_speedup') and (s:=describe(items,k)) is not None}
        entry['all_equal_f1']=all(i['equal_f1'] for i in items);paired_summary.append(entry)
    (args.output/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    (args.output/'paired_summary.json').write_text(json.dumps(paired_summary,indent=2)+'\n')
    # Freeze uses the approved margin. Analysis never tunes it from the results.
    acceptance=review_acceptance(paired_summary)
    (args.output/'review_acceptance.json').write_text(json.dumps(acceptance,indent=2)+'\n')
    csv_write(args.output/'paired_effects.csv',effects);csv_write(args.output/'paired_missing.csv',missing)
    backend_effects,backend_missing=paired_backends(rows)
    csv_write(args.output/'backend_effects.csv',backend_effects);csv_write(args.output/'backend_missing.csv',backend_missing)
    backend_groups=defaultdict(list)
    bg_names=['code_sha256','cohort','group','family','size_parameter','track','language','contrast','scenario','top_k','ttl',
              'edge_fraction','path_length','constraint_limit','constraint_extra_distance','sensitivity','negative_fraction','label_noise','completeness']
    for row in backend_effects:backend_groups[tuple(row.get(k) for k in bg_names)].append(row)
    backend_summaries=[]
    for key,items in backend_groups.items():
        entry=dict(zip(bg_names,key));entry['paired_runs']=len(items)
        entry['exact_pairs']=sum(r['both_exact_recovery'] for r in items)
        measures={name for r in items for name in r if name.endswith('_difference') or name in {'worker_wall_speedup','wsc_ratio_dtrm_to_baseline'}}
        entry['effects']={k:s for k in sorted(measures) if (s:=describe(items,k)) is not None}
        backend_summaries.append(entry)
    (args.output/'backend_summary.json').write_text(json.dumps(backend_summaries,indent=2)+'\n')
    (args.output/'inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    complete=[r for r in rows if r['status'] in EVALUATED_STATUSES];quality=[r for r in complete if r['track']=='full_acl']
    if quality:
        grouped_plot=defaultdict(list)
        for r in quality:grouped_plot[r['method']].append(r['f1'])
        fig,ax=plt.subplots(figsize=(10,4));labels=sorted(grouped_plot)
        ax.boxplot([grouped_plot[m] for m in labels],tick_labels=labels,showmeans=True)
        ax.set_ylabel('F1 on complete request universe');ax.set_ylim(-.03,1.03);ax.tick_params(axis='x',rotation=25)
        ax.set_title('Completed jobs only; failures retained in tables\nPopulations are not independent application domains')
        fig.tight_layout();fig.savefig(args.output/'full_acl_f1.png',dpi=180);fig.savefig(args.output/'full_acl_f1.pdf');plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        colors={method:plt.cm.tab10(i%10) for i,method in enumerate(labels)}
        for method in labels:
            subset=[r for r in quality if r['method']==method]
            valid=[r for r in subset if r.get('wsc_ratio') is not None]
            if valid:axes[0].scatter([r['f1'] for r in valid],[r['wsc_ratio'] for r in valid],label=method,color=colors[method],alpha=.6)
            timed=[r for r in subset if r.get('peak_rss_gib') is not None]
            if timed:axes[1].scatter([r['worker_wall_seconds'] for r in timed],[r['peak_rss_gib'] for r in timed],label=method,color=colors[method],alpha=.6)
        axes[0].set(xlabel='F1',ylabel='WSC/reference, same language');axes[1].set(xlabel='End-to-end worker seconds',ylabel='Peak RSS including children (GiB)')
        axes[1].set_xscale('log');axes[1].legend(fontsize=7);fig.tight_layout()
        fig.savefig(args.output/'complexity_resources.png',dpi=180);fig.savefig(args.output/'complexity_resources.pdf');plt.close(fig)
    lines=['# Kết quả thực nghiệm ABAC/ReBAC', '',
           'Báo cáo được sinh từ manifest; job lỗi, timeout và job chưa chạy đều được giữ.', '',
           'Phạm vi DTRM: `author_dtrm` là release trên runtime điều chỉnh với entropy/sklearn tie-break; '
           '`dtrm` là bản tích hợp Python với Gini/WSC/canonical tie-break và các gate riêng. ABAC, log thiếu và '
           'inheritance được ghi là extension. Bài [SACMAT 2020](https://www3.cs.stonybrook.edu/~stoller/papers/sacmat2020.pdf) '
           'không chứng minh hiệu quả các extension này. Xem `docs/DTRM_INTEGRATION_PLAN_2026-10-04.md`.', '',
           f"Tổng số job: {len(rows)}. Trạng thái: {dict(Counter(r['status'] for r in rows))}.", '',
           'Đơn vị chính của scaling là quần thể nguồn. Khoảng tin cậy 95% dùng bootstrap quần thể rồi seed bên trong; '
           'trường hợp chỉ có một lần chạy không có khoảng tin cậy. Các batch không được tính là lần lặp độc lập.', '',
           'Các số trung bình gồm lượt hoàn tất và lượt insufficient_supervision có policy đã được đánh giá; '
           'policy rỗng/giữ nguyên do thiếu nhãn không bị loại để làm đẹp chất lượng. Lỗi/timeout/pending giữ riêng trong summary. '
           'Audit đề xuất trước review xét toàn hàng đợi đã xếp hạng, trước khi áp dụng ngân sách K.', '',
           '`wsc_ratio` và `rule_jaccard` cũ dùng policy tham chiếu thô. Khi có reference đã kiểm chứng, '
           '`wsc_ratio_simplified_reference` và hai chiều `syntactic_similarity` dùng policy gốc đã giản lược. '
           'Metric không biểu diễn được được giữ với trạng thái riêng. `backend_effects.csv` chỉ so WSC khi cả hai '
           'arm phục hồi chính xác trong cùng ngôn ngữ; thời gian end-to-end là `worker_wall_seconds`.', '',
           '| Dataset | Nhánh/phương pháp | Track | Seed | F1 | FP/FN | WSC | Trạng thái |',
           '|---|---|---|---:|---:|---|---:|---|']
    for r in rows[:250]:
        lines.append(f"| {r['dataset']} | {r.get('backend',r['method'])} / {r['method']} / {r.get('language','')} | {r['track']} | {r['seed']} | "
                     f"{r.get('f1','')} | {r.get('fp','')}/{r.get('fn','')} | {r.get('wsc','')} | {r['status']} |")
    if len(rows)>250:lines += ['',f'Bảng trên hiển thị 250/{len(rows)} job; toàn bộ job và trạng thái nằm trong `runs.csv`.']
    project_quality=[r for r in quality if r['method']=='bottomup']
    if project_quality:
        lines += ['', '## Độ gọn và phụ thuộc ID của bottom-up', '',
                  'F1=1 chỉ xác nhận tập quyền trên snapshot được đo. Rule phụ thuộc ID và WSC lớn vẫn là hạn chế; '
                  'cần phép đo heldout và cập nhật để đánh giá khái quát hóa. WSC ratio chỉ dùng reference cùng ngôn ngữ.', '',
                  '| Dataset | F1 | Rule | Rule phụ thuộc ID | WSC/reference | Worker (s) | Peak RSS (GiB) |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for r in project_quality[:100]:
            ratio=r.get('wsc_ratio');rss=r.get('peak_rss_gib')
            lines.append(f"| {r['dataset']} | {r['f1']:.4f} | {r['rule_count']} | {r['identity_rule_count']} | "
                         f"{f'{ratio:.3f}' if ratio is not None else ''} | {r['worker_wall_seconds']:.3f} | "
                         f"{f'{rss:.3f}' if rss is not None else ''} |")
        if len(project_quality)>100:lines+=['','Hiển thị 100 lượt đầu; toàn bộ số đo nằm trong `runs.csv`.']
    failures=[r for r in rows if r['status'] not in EVALUATED_STATUSES|{'pending'}]
    if failures:
        lines+=['','## Lượt không hoàn tất', '',
                'Không gán F1=0 cho lỗi và không loại chúng khỏi số lượt dự kiến. Đọc tỷ lệ hoàn tất cùng chất lượng của các lượt thành công.', '',
                '| Dataset | Method | Seed | Trạng thái | Loại lỗi | Nguyên nhân |',
                '|---|---|---:|---|---|---|']
        for r in failures[:100]:
            reason=str(r.get('error','')).replace('|','/').replace('\n',' ')[:240]
            lines.append(f"| {r['dataset']} | {r['method']} | {r['seed']} | {r['status']} | {r.get('failure_kind','')} | {reason} |")
        if len(failures)>100:lines+=['','Hiển thị 100 lỗi đầu; toàn bộ lỗi và log gốc được giữ trong `runs.csv` và thư mục job.']
    lines += ['', 'Chi tiết: `summary.json`, `runs.csv`, `paired_effects.csv`, `paired_summary.json`, `backend_effects.csv`, `backend_summary.json`; '
              'rule, lịch thay đổi và log từng batch nằm trong thư mục job.', '',
              'WSC của PATH không được so trực tiếp với ABAC/ORAL. Review dùng oracle mô phỏng; '
              'precision sau review không chứng minh chất lượng khai phá. Phải xem các số đo trước review và phần delta chưa phục hồi.', '',
              'Kết quả pilot chỉ dùng để kiểm tra tính đúng và chi phí. Tuyên bố cải thiện cần các cặp seed/quần thể trong benchmark đầy đủ.']
    if acceptance:
        lines += ['', '## Tiêu chí cải thiện review trên quần thể xác nhận', '',
                  'Chỉ hỗ trợ cải thiện khi cận dưới CI 95% của chênh lệch mean-batch F1 ≥ −0.005 và '
                  'cận trên CI của chênh lệch số review < 0. Hai phương pháp cùng review 0 lần không chứng minh giảm review. '
                  'Phải đọc cùng tỷ lệ hoàn tất và các cặp bị thiếu; xem `review_acceptance.json`.']
    (args.output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(f'Analyzed {len(rows)} jobs, {len(effects)} paired effects; {args.output}',flush=True)

if __name__=='__main__':main()
