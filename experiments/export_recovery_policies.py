"""Reviewable policy bundle; preserves learned bytes and validation selection."""
import json
from pathlib import Path
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.run_recovery_wsc import OUT,read
from src.research.log_adapter import load_catalogue,file_hash
from src.research.reporting import oral_catalogue_text
from src.research.population_generator_v1 import write_json


def main():
    models=read(OUT/'models.lock.json');selected=read(OUT/'selection.lock.json')['choices']
    entries=[];archive=OUT/'policy_artifacts.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as bundle:
        for family in ['eWorkforce','e-doc']:
            for rep in ['R0','R1']:
                graph=OUT/'inputs'/family/rep/'graph.json'
                bundle.write(graph,f'graphs/{family}/{rep}/graph.json')
                bundle.writestr(f'graphs/{family}/{rep}/objects.oral',oral_catalogue_text(load_catalogue(graph)))
        for m in models:
            folder='unbounded' if m['budget'] is None else f'wsc_{m["budget"]}'
            prefix=f'policies/{m["fit_id"]}/{folder}'
            for name,path in [('policy.json',Path(m['policy'])),('policy.oral',Path(m['policy']).with_suffix('.oral')),('report.json',Path(m['report']))]:
                bundle.write(path,prefix+'/'+name)
            entries.append(dict(fit_id=m['fit_id'],budget=m['budget'],representation=m['representation'],
                family=m['family'],supervision=m['supervision'],method=m['method'],body=m['body'],wsc=m['wsc'],
                policy_json=prefix+'/policy.json',policy_oral=prefix+'/policy.oral',policy_sha256=m['policy_sha256'],
                oral_sha256=file_hash(Path(m['policy']).with_suffix('.oral')),
                graph=f'graphs/{m["family"]}/{m["representation"]}/graph.json',
                selected_on_validation=any(m['policy'] in c['policies'] for c in selected)))
        for name in ['protocol.lock.json','models.lock.json','fit_freeze.json','selection.lock.json','fit_processes.json',
                     'integrity_audit.json','independent_audit.json','tests_receipt.json','postprocessing.lock.json',
                     'control_reuse_equivalence.json','small_grammar_diagnostic.json','results.csv','summary.json',
                     'paired_contrasts.json','decision.json','report.md','audit_report.md','small_grammar_report.md']:
            bundle.write(OUT/name,'evidence/'+name)
        if (OUT/'runtime_compatibility_repair.json').exists():bundle.write(OUT/'runtime_compatibility_repair.json','evidence/runtime_compatibility_repair.json')
        for p in (OUT/'semantic_source').glob('*/*.json'):
            bundle.write(p,'semantic_source/'+str(p.relative_to(OUT/'semantic_source')))
        bundle.writestr('manifest.json',json.dumps(dict(policies=entries,semantics='PERMIT-only, default DENY',
            scope='reviewable outputs and public graphs; not a self-contained retraining environment'),indent=2)+'\n')
        bundle.writestr('README.md','# Policy artifacts\n\n'
            'Each policy is PERMIT-only with default DENY. ORAL2 here includes native negated predicates (ORAL2− in the literature).\n\n'
            'manifest.json maps every policy to its public graph, budget, source-label regime and hashes. '
            'Combine graphs/<family>/<representation>/objects.oral with any matching policy.oral to evaluate it in the native ORAL implementation. '
            'policy.json and graph.json support the checked Python evaluator.\n\n'
            'Validation selections are unchanged; all other test frontier points describe frozen configurations. '
            'Optimal certificates name their scope. Full-label policies are diagnostics, not sparse-log results. '
            'Resource/search/solver limits and undefined precision remain in the evidence files.\n\n'
            'This bundle supports inspecting and checking outputs. Retraining also needs the original confirmed logs, '
            'frozen source and pinned Python/Java environment retained in the research workspace. '
            'The graphs are synthetic, derived from the retained author case-study generators; provenance and constructor hashes accompany semantic mappings.\n')
    write_json(OUT/'policy_bundle_receipt.json',dict(path=str(archive),sha256=file_hash(archive),bytes=archive.stat().st_size,policies=len(entries)))
    by_path={m['policy']:m for m in models}
    lines=['# Policy được chọn bằng validation','',
        'Mỗi cấu hình giữ năm policy tương ứng năm seed log. Các đường WSC còn lại nằm trong gói policy; không thay lựa chọn theo test.',
        '',f'[Gói tất cả {len(entries)} policy và graph công khai]({archive})','']
    for c in selected:
        lines.append(f'## {c["family"]} / {c["representation"]} / {c["method"]}, body {c["body"]}')
        lines+=['',f'Trạng thái: {c["status"]}; ngân sách: {c.get("budget","không có policy")}.','']
        for path in c['policies']:
            m=by_path[path];native=OUT/'native_source'/m['family']/m['representation']/m['policy_sha256'][:20]/'policy.oral'
            links=f'[ORAL]({Path(path).with_suffix(".oral")}) · [JSON]({path}) · [receipt]({m["report"]})'
            if native.exists():links+=f' · [graph + policy đã kiểm tra native]({native})'
            lines.append(f'- {m["supervision"]}: WSC {m["wsc"]}; {links}')
        lines.append('')
    (OUT/'selected_policies.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(policies=len(entries),archive_bytes=archive.stat().st_size)))


if __name__=='__main__':main()
