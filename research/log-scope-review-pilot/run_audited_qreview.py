"""Audit-only amendment driver; frozen discovery/ranking/gates remain unchanged."""
from pathlib import Path
import sys,json,hashlib,gzip
BASE=Path(__file__).resolve().parent
SOURCE=BASE/'source'
sys.path[:0]=[str(SOURCE),str(SOURCE/'experiments'),str(BASE/'audit_tools')]
import run_qreview_pilot as controller
from scope_verify_fixed import check_scope_run,gz
from run_revision import write_json,sha_file


def fixed_verify(task):
    result=check_scope_run(task)
    out,row=task;folder=Path(out)/row['folder']
    frames=gz(folder/'operational_trace.json.gz')
    sequence=json.loads((folder/'review_sequence.json').read_text())
    assert sequence==[dict(batch=f['batch_id'],review_order=f['review_order'],outcomes=f['outcomes']) for f in frames]
    assert isinstance(result['score_records'],int)
    result['dynamic_Q_selection_independently_verified']=True
    result['exact_review_sequence_export_verified']=True
    result['audit_only_amendment']='Rename local Q score mapping so scalar score_records counter is retained'
    return result


ORIGINAL_QUALITY=controller.quality

def resume_quality(out,m,stage,seeds,workers):
    raw=out/f'raw_{stage}_index.json'
    if not raw.exists() or (out/f'{stage}_independent_audit.json').exists():
        return ORIGINAL_QUALITY(out,m,stage,seeds,workers)
    controller.source_unchanged(m)
    protocol=json.loads((out/('dev_protocol.json' if stage=='dev' else 'pilot_protocol.json')).read_text())
    assert protocol['source_sha256']==m['source_sha256']
    payload=json.loads(raw.read_text());rows=payload['rows'];groups=payload['groups']
    expected={(ds,s,st,p) for ds in controller.DOMAINS for s in seeds for st in controller.STRATEGIES for p in controller.PROFILES}
    assert len(rows)==162 and {(r['dataset'],r['seed'],r['strategy'],r['method']) for r in rows}==expected
    assert payload['source_sha256']==m['source_sha256']
    # No generation/reviewer rerun: validate and read back every existing frozen cell.
    audits=controller.core.parallel(fixed_verify,[(str(out),r) for r in rows],workers)
    write_json(out/f'{stage}_independent_audit.json',dict(status='passed',source_sha256=m['source_sha256'],cells=162,
        reviewed=sum(a['reviewed'] for a in audits),approved=sum(a['approved'] for a in audits),
        score_records=sum(a['score_records'] for a in audits),checks=audits,
        amendment_sha256=sha_file(BASE/'audit_tools/scope_verify_fixed.py')))
    if stage=='dev':
        history=[h for g in groups for h in g['history']];assert len(history)==108
        write_json(out/'historical_m0_audit.json',dict(status='passed',pairs=108,checks=history))
    mechanisms=controller.core.parallel(controller.mechanism_case,[(str(out),g,stage) for g in groups],workers)
    result=controller.analyze(out,rows,stage,mechanisms);controller.source_unchanged(m)
    print(stage.upper(),'COMPLETE',json.dumps(result),flush=True)


def main():
    args=sys.argv[1:];out=Path(args[args.index('--output')+1]).resolve() if '--output' in args else controller.OUTPUT
    out.mkdir(parents=True,exist_ok=True)
    code={str(p.relative_to(BASE)):sha_file(p) for p in [Path(__file__),BASE/'audit_tools/scope_verify_fixed.py']}
    amendment=dict(reason='Audit metadata counter was shadowed by Q score dictionary; all 162 per-cell assertions passed before aggregation failed',
        original_verifier_sha256=sha_file(SOURCE/'experiments/scope_verify.py'),files=code,
        discovery_review_quality_and_gate_code_unchanged=True,existing_complete_quality_cells_reused=True)
    path=out/'audit_amendment.json'
    if path.exists():assert json.loads(path.read_text())==amendment
    else:write_json(path,amendment)
    controller.verify_task=fixed_verify
    controller.quality=resume_quality
    controller.main()

if __name__=='__main__':main()
