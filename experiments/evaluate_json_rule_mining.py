"""Paired direct-JSON incremental mining and one-shot global mining."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import random
import shutil
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.incremental.extracted_json import ExtractionInputError, read_document
from src.incremental.json_mining import FrozenJsonPolicy, compile_permissions, materialize, split_policy, write_json
from src.incremental.json_semantics import audit_source, canonical, digest
from src.research.json_rule_mining import (FixedReferenceReviewer, JsonRuleMiner, PublicRuleDomain,
                                         ReceivedRuleAdapter, RuleMiningConfig, semantic_metrics)

SEEDS = [42, 7, 11, 23, 47, 101]
MODES = ['p0', 'incremental', 'global']


def source_hashes():
    files = [*sorted((ROOT/'src/incremental').glob('*.py')), ROOT/'src/abac_parser.py',
             ROOT/'src/biclique.py', ROOT/'src/research/json_rule_mining.py', Path(__file__)]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def source_batches(targets, rules_by_id, config):
    groups = sorted(targets, key=lambda g: g['id'])
    random.Random(config.order_seed).shuffle(groups)
    size, remainder = divmod(len(groups), config.batches)
    batches = []
    offset = 0
    for batch in range(config.batches):
        count = size+(batch < remainder)
        assigned = groups[offset:offset+count]
        offset += count
        batches.append(dict(batch=batch, group_ids=[g['id'] for g in assigned],
            rules=[deepcopy(rules_by_id[k]) for g in assigned for k in sorted(g['source_ids'])]))
    return batches


def quality_row(seed, mode, snapshots, truth, initial, targets, miners, initial_rules):
    permissions = {(cid, *q) for cid, qs in snapshots.items() for q in qs}
    reference = {(cid, *q) for cid, qs in truth.items() for q in qs}
    p0 = {(cid, *q) for cid, qs in initial.items() for q in qs}
    delta = reference-p0
    recovered = sum(set(map(tuple, t['delta'])) <= permissions for t in targets)
    selected = list(miners.values()) if miners else []
    reviewed = sum(m.reviewed for m in selected)
    approved = sum(m.approved for m in selected)
    proposals = sum(m.generated_candidates for m in selected)
    valid = sum(m.valid_candidates for m in selected)
    rules = [r for m in selected for r in m.current_rules] if selected else [r for rs in initial_rules.values() for r in rs]
    return dict(seed=seed, mode=mode, **semantic_metrics(permissions, reference),
        target_permissions=len(delta), recovered_permissions=len(delta & permissions),
        permission_recovery_rate=len(delta & permissions)/len(delta) if delta else None,
        targets=len(targets), recovered_targets=recovered,
        full_target_recovery=recovered/len(targets) if targets else None,
        candidate_count=proposals, valid_candidate_count=valid,
        candidate_precision=valid/proposals if proposals else None,
        reviewed=reviewed, approved=approved, review_precision=approved/reviewed if reviewed else None,
        final_rules=len(rules), final_wsc=sum(r.complexity for r in rules),
        mining_passes=sum(m.mining_passes for m in selected))


def run_pair(seed, rules, constraints, coverage, contexts, domain, config, output):
    output.mkdir(parents=True)
    base, targets = split_policy(coverage, seed, config.holdout_fraction)
    rules_by_id = {canonical(r['id']): r for r in rules if r['effect'] == 'Permit'}
    base_cover = set().union(*(g['coverage'] for g in base)) if base else set()
    initial = {cid: {tuple(q[1:]) for q in base_cover if q[0] == cid} for cid in contexts}
    initial_rules = {cid: compile_permissions(qs, 'p0') for cid, qs in initial.items()}
    truth = {cid: c['allowed'] for cid, c in contexts.items()}
    batches = source_batches(targets, rules_by_id, config)
    split = dict(seed=seed, order_seed=config.order_seed,
        base=[dict(group_id=g['id'], source_ids=g['source_ids']) for g in base],
        targets=[dict(group_id=g['id'], source_ids=g['source_ids'], delta=sorted(g['delta'])) for g in targets],
        public_deny_ids=[canonical(r['id']) for r in rules if r['effect'] == 'Deny'],
        public_constraint_ids=[canonical(c['id']) for c in constraints])
    assigned = [k for g in [*base, *targets] for k in g['source_ids']]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(rules_by_id):
        raise RuntimeError('Permit source partition lost or duplicated an assertion')
    write_json(output/'split.json', split)
    write_json(output/'initial_source_rules.json', [rules_by_id[k] for g in base for k in g['source_ids']])
    for batch in batches:
        write_json(output/'input_batches'/f"batch_{batch['batch']:02d}.json", batch)
    all_miners, adapter_checks = {}, []
    for mode in ['incremental', 'global']:
        adapter = ReceivedRuleAdapter(domain)
        miners = {cid: JsonRuleMiner(domain, cid, initial_rules[cid], config) for cid in contexts}
        reviewers = {cid: FixedReferenceReviewer(compile_permissions(truth[cid], 'reference'),
                     miner.users, miner.objects, truth[cid]) for cid, miner in miners.items()}
        # The global branch receives one flattened collection and mines once.
        ingest_batches = batches if mode == 'incremental' else [dict(batch=config.batches-1,
                          rules=[r for batch in batches for r in batch['rules']])]
        received = set()
        materialization_seconds = 0.
        adapter_verification_seconds = 0.
        for batch in ingest_batches:
            facts = {cid: [] for cid in contexts}
            for rule in batch['rules']:
                started = perf_counter()
                cover, fresh = adapter.receive(rule)
                source_id = canonical(rule['id'])
                received.add(source_id)
                for cid in contexts:
                    facts[cid].append((source_id, cover[cid]))
                materialization_seconds += perf_counter()-started
                # Reference coverage is used only in this post-ingestion audit.
                started = perf_counter()
                actual = {(cid, *q) for cid, qs in cover.items() for q in qs}
                if actual != coverage[source_id]:
                    raise RuntimeError('visible-rule adapter differs from reference materialization')
                adapter_checks.append(dict(mode=mode, source_id=source_id, fresh=fresh, equal=True))
                adapter_verification_seconds += perf_counter()-started
            for cid, miner in miners.items():
                updates = miner.ingest(facts[cid])
                miner.run_pass(mode, updates, reviewers[cid], batch['batch'],
                    config.review_per_batch if mode == 'incremental' else config.batches*config.review_per_batch,
                    received)
        if any(m.mining_passes != (config.batches if mode == 'incremental' else 1) for m in miners.values()):
            raise RuntimeError('incorrect number of discovery passes')
        write_json(output/mode/'adapter.json', dict(materialization_calls=adapter.materialization_calls,
                   received_source_ids=sorted(received), visible_materialization_seconds=materialization_seconds,
                   verification_seconds=adapter_verification_seconds))
        for cid, miner in miners.items():
            leaf = output/mode/cid
            started = perf_counter()
            document = miner.export()
            exported = FrozenJsonPolicy(document, domain.catalogue)
            if exported.permissions != miner.permissions():
                raise RuntimeError('export round-trip changed permissions')
            miner.seconds['verification_export_roundtrip'] += perf_counter()-started
            write_json(leaf/'policy.json', document)
            write_json(leaf/'permissions.json', sorted(miner.permissions()))
            write_json(leaf/'initial_permissions.json', sorted(initial[cid]))
            write_json(leaf/'provenance.json', miner.graph.document())
            write_json(leaf/'candidates.json', miner.events)
            write_json(leaf/'batches.json', miner.steps)
            write_json(leaf/'snapshots.json', [dict(batch=step['batch'], permissions=sorted(qs))
                       for step, qs in zip(miner.steps, miner.snapshots)])
            write_json(leaf/'incremental_audit.json', miner.audit)
            write_json(leaf/'missing_permissions.json', miner.missing_reasons(truth[cid]))
            write_json(leaf/'false_permissions.json', sorted(miner.permissions()-truth[cid]))
            write_json(leaf/'phase_timings.json', dict(miner.seconds))
            write_json(leaf/'verification.json', dict(export_roundtrip=True, accepted_within_truth=True,
                deny_violations=0, compaction_preserved_permissions=True,
                mining_passes=miner.mining_passes, exact_prefix_audits=len(miner.audit)))
        all_miners[mode] = miners
        print(f'{seed} {mode}: review={sum(m.reviewed for m in miners.values())} verified', flush=True)
    rows = [quality_row(seed, 'p0', initial, truth, initial, split['targets'], None, initial_rules)]
    for mode, miners in all_miners.items():
        rows.append(quality_row(seed, mode, {cid: m.permissions() for cid, m in miners.items()},
                                truth, initial, split['targets'], miners, initial_rules))
    comparisons = []
    for cid in contexts:
        left, right = all_miners['incremental'][cid], all_miners['global'][cid]
        if left.graph.document() != right.graph.document():
            raise RuntimeError('paired branches received different final permission evidence')
        expected = truth[cid]-initial[cid]
        if left.graph.permissions != expected:
            raise RuntimeError('complete JSON input does not account for all missing reference permissions')
        a, b = left.permissions(), right.permissions()
        def explain(q, miner):
            return ('no_generated_candidate' if q not in miner.ever_proposed else
                    'only_invalid_candidates' if q not in miner.ever_valid else 'valid_candidate_not_accepted')
        delta = dict(context=cid, intersection=len(a & b), union=len(a | b),
                     jaccard=len(a & b)/len(a | b) if a | b else 1., equal=a == b,
                     same_final_input_graph=True,
                     incremental_only=[dict(permission=q, other_branch_history=explain(q, right)) for q in sorted(a-b)],
                     global_only=[dict(permission=q, other_branch_history=explain(q, left)) for q in sorted(b-a)])
        comparisons.append(delta)
    total_intersection = sum(c['intersection'] for c in comparisons)
    total_union = sum(c['union'] for c in comparisons)
    comparison = dict(seed=seed, intersection=total_intersection, union=total_union,
        jaccard=total_intersection/total_union if total_union else 1.,
        incremental_only=sum(len(c['incremental_only']) for c in comparisons),
        global_only=sum(len(c['global_only']) for c in comparisons), contexts=comparisons,
        interpretation='Historical candidate availability explains each side; not a causal intervention on ranking alone.')
    curves = []
    for index in range(config.batches):
        states = {cid: m.snapshots[index] for cid, m in all_miners['incremental'].items()}
        permissions = {(cid, *q) for cid, qs in states.items() for q in qs}
        reference = {(cid, *q) for cid, qs in truth.items() for q in qs}
        p0 = {(cid, *q) for cid, qs in initial.items() for q in qs}
        steps = [m.steps[index] for m in all_miners['incremental'].values()]
        curves.append(dict(json_batches_seen=index+1, received_permit_rows=steps[0]['received_source_count'],
            **semantic_metrics(permissions, reference),
            recovered_permissions=len((reference-p0) & permissions),
            target_permissions=len(reference-p0), reviewed=sum(s['reviewed'] for s in steps),
            approved=sum(s['approved'] for s in steps)))
    write_json(output/'adapter_verification.json', adapter_checks)
    write_json(output/'results.json', rows)
    write_json(output/'comparison.json', comparison)
    write_json(output/'progress_by_json_received.json', curves)
    return rows, comparison


def aggregate(rows):
    fields = ['true_positive_permissions', 'false_positive_permissions', 'false_negative_permissions',
              'allowed_permissions', 'truth_permissions', 'target_permissions', 'recovered_permissions',
              'targets', 'recovered_targets', 'candidate_count', 'valid_candidate_count',
              'reviewed', 'approved', 'final_rules', 'final_wsc', 'mining_passes']
    out = {k: sum(r[k] for r in rows) for k in fields}
    for metric, numerator, denominator in [('semantic_precision', 'true_positive_permissions', 'allowed_permissions'),
        ('semantic_recall', 'true_positive_permissions', 'truth_permissions'),
        ('permission_recovery_rate', 'recovered_permissions', 'target_permissions'),
        ('full_target_recovery', 'recovered_targets', 'targets'),
        ('candidate_precision', 'valid_candidate_count', 'candidate_count'),
        ('review_precision', 'approved', 'reviewed')]:
        out[metric] = out[numerator]/out[denominator] if out[denominator] else None
    den = out['allowed_permissions']+out['truth_permissions']
    out['semantic_f1'] = 2*out['true_positive_permissions']/den if den else None
    return out


def report(root, rows, comparisons, config):
    pooled = {mode: aggregate([r for r in rows if r['mode'] == mode]) for mode in MODES}
    metrics = ['semantic_precision', 'semantic_recall', 'semantic_f1', 'permission_recovery_rate',
               'full_target_recovery', 'candidate_precision', 'review_precision', 'final_wsc', 'reviewed']
    macro = {mode: {k: (sum(xs)/len(xs) if (xs := [r[k] for r in rows if r['mode'] == mode and r[k] is not None]) else None)
                   for k in metrics} for mode in MODES}
    prefixes = [e for p in root.glob('seed_*/incremental/*/incremental_audit.json') for e in read_document(p)]
    verification = dict(complete_pairs=len(comparisons), exact_prefix_checks=len(prefixes),
        exact_bicliques_equal=all(p['exact_bicliques_equal'] for p in prefixes),
        exact_candidates_equal=all(p['exact_candidates_equal'] for p in prefixes),
        all_accepted_permissions_within_truth=all(r['false_positive_permissions'] == 0 for r in rows),
        global_passes_per_context=1, incremental_passes_per_context=config.batches,
        actual_review_budget_per_context_incremental=config.batches*config.review_per_batch,
        actual_review_budget_per_context_global=config.batches*config.review_per_batch,
        independent_confirmation=False, access_events_generated=0, fixed_ground_truth=True)
    write_json(root/'summary.json', dict(pooled=pooled, macro=macro, comparisons=comparisons, verification=verification,
        candidate_precision_unit='candidate/pool occurrences, repeated across incremental batches',
        note='Oracle-reviewed policy precision is a safety invariant, not raw miner accuracy.'))
    write_json(root/'verification.json', verification)
    phases = Counter()
    timings = {}
    for mode in ['incremental', 'global']:
        phases = Counter()
        for p in root.glob(f'seed_*/{mode}/*/phase_timings.json'):
            phases.update(read_document(p))
        adapter = sum(read_document(p)['visible_materialization_seconds'] for p in root.glob(f'seed_*/{mode}/adapter.json'))
        adapter_audit = sum(read_document(p)['verification_seconds'] for p in root.glob(f'seed_*/{mode}/adapter.json'))
        timings[mode] = dict(phase_seconds=dict(phases), visible_rule_materialization_seconds=adapter,
            discovery_seconds=adapter+sum(v for k, v in phases.items() if not k.startswith('verification_')),
            adapter_verification_seconds=adapter_audit,
            verification_seconds=adapter_audit+sum(v for k, v in phases.items() if k.startswith('verification_')))
    write_json(root/'phase_timings.json', dict(modes=timings,
        note='Descriptive single serial campaign with caches and audits; no speedup claim. Shared preparation is reported separately.'))
    pct = lambda x: '—' if x is None else f'{x:.2%}'
    labels = dict(p0='P0', incremental='Gia tăng', **{'global': 'Toàn cục một lần'})
    lines = ['# Kiểm chứng khai phá trực tiếp từ policy JSON', '',
        'Ground truth tạm thời cố định lấy từ bộ 100 policy và bản diễn giải đã lưu. Đầu vào khai phá là rule JSON; không sinh log hoặc request.',
        f'Gia tăng nhận {config.batches} batch; toàn cục nhận cùng toàn bộ phần JSON bổ sung và khai phá một lần. Mỗi context có cùng trần {config.batches*config.review_per_batch} actual reviews.', '',
        'Các tỷ lệ sau là pooled theo seed/context. Candidate precision đếm candidate/pool trước review; các candidate có thể lặp giữa batch.', '',
        '| Nhánh | Semantic precision / recall / F1 | Quyền thiếu phục hồi | Target đủ | Candidate precision | Approved / review | WSC |',
        '|---|---|---:|---:|---:|---:|---:|']
    for mode in MODES:
        r = pooled[mode]
        lines.append(f"| {labels[mode]} | {pct(r['semantic_precision'])} / {pct(r['semantic_recall'])} / {pct(r['semantic_f1'])} | {r['recovered_permissions']}/{r['target_permissions']} ({pct(r['permission_recovery_rate'])}) | {r['recovered_targets']}/{r['targets']} | {pct(r['candidate_precision'])} | {r['approved']}/{r['reviewed']} | {r['final_wsc']} |")
    lines.extend(['', 'Precision sau reviewer oracle phản ánh điều kiện duyệt; dùng candidate precision và review precision để đọc chất lượng trước duyệt. P0 không có review nên các tỷ lệ đó là N/A.', '',
        '| Seed | Gia tăng: recovery / target đủ / review | Toàn cục: recovery / target đủ / review | Jaccard policy cuối | Chỉ gia tăng | Chỉ toàn cục |',
        '|---|---|---|---:|---:|---:|'])
    for comp in comparisons:
        rs = {r['mode']: r for r in rows if r['seed'] == comp['seed']}
        a, b = rs['incremental'], rs['global']
        lines.append(f"| {comp['seed']} | {pct(a['permission_recovery_rate'])} / {a['recovered_targets']}/{a['targets']} / {a['reviewed']} | {pct(b['permission_recovery_rate'])} / {b['recovered_targets']}/{b['targets']} / {b['reviewed']} | {pct(comp['jaccard'])} | {comp['incremental_only']} | {comp['global_only']} |")
    lines.extend(['',
        f"Đạt {len(prefixes)} kiểm tra chính xác biclique/candidate trên cùng graph và policy. Hai nhánh nhận cùng tập quyền có provenance ở cuối. Toàn cục khai phá đúng một lần/context; kiểm tra global ở các prefix gia tăng chỉ là audit và không cập nhật policy.",
        '', 'Mỗi seed có `comparison.json` liệt kê quyền chỉ một nhánh cấp cùng lịch sử proposal ở nhánh còn lại; `missing_permissions.json` phân biệt chưa có candidate, chỉ candidate sai và từng có candidate đúng chưa được chấp nhận. Đây là mô tả trace, không tách tác động nhân quả của riêng ranking.',
        '', 'Độ khớp được đo trên catalogue đã đóng băng; đây là tái dựng policy từ assertion đã cung cấp, không đánh giá lại bản dịch ngôn ngữ tự nhiên. Các seed đã dùng không được gọi là confirmation độc lập mới.',
        '', 'Không dùng activation, survival hoặc RMST. `progress_by_json_received.json` biểu diễn tiến triển theo lượng JSON đã nhận. `phase_timings.json` tách công đoạn và chi phí audit; không suy speedup từ lượt đo này.',
        '', 'Xem `summary.json` cho cả macro và pooled; `results.json` cho toàn bộ ba nhánh từng seed; `preregistration.json`, `freeze.json` và `artifact_hashes.json` cho cấu hình và provenance.'])
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')


class NoTruncatedLattice(logging.Handler):
    def emit(self, record):
        if 'cap reached' in record.getMessage():
            raise RuntimeError('biclique enumerator reached its lattice cap; partial results are not accepted')


def run_campaign(source, repairs, catalogue_path, root, config=RuleMiningConfig(), seeds=SEEDS, max_queries=2_000_000):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('split seeds must be nonempty and unique')
    if root.exists():
        raise ValueError('a new output directory is required')
    root.mkdir(parents=True)
    initial_hashes = source_hashes()
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(), split_seeds=list(seeds),
        config=config.document(), config_sha256=digest(config.document()),
        source_files={name: dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                      for name, p in [('source', source), ('repairs', repairs), ('catalogue', catalogue_path)]},
        implementation_sha256=initial_hashes, independent_confirmation=False,
        python=sys.version, libraries={k: importlib.metadata.version(k) for k in ['numpy', 'networkx']})
    write_json(root/'preregistration.json', protocol)
    (root/'inputs').mkdir(exist_ok=True)
    for name, p in [('source.json', source), ('repairs.json', repairs), ('catalogue.json', catalogue_path)]:
        shutil.copy2(p, root/'inputs'/name)
    started = perf_counter()
    rules, constraints, audit, manifest = audit_source(source, repairs)
    catalogue = read_document(catalogue_path)
    catalogue['actions'] = sorted({a for r in rules for a in r['actions']})
    coverage, contexts, verification = materialize(rules, constraints, catalogue, max_queries)
    if verification['issues']:
        write_json(root/'blocked.json', verification)
        raise ExtractionInputError('ground truth has unresolved semantics')
    domain = PublicRuleDomain(catalogue, [r for r in rules if r['effect'] == 'Deny'], constraints, max_queries)
    write_json(root/'preparation.json', dict(seconds=perf_counter()-started, verification=verification,
        public_verification=domain.verification, source_rows=len(audit),
        permit_rules=sum(r['effect'] == 'Permit' for r in rules), deny_rules=len(domain.deny_rules),
        constraints=len(constraints)))
    write_json(root/'source_audit.json', audit)
    write_json(root/'catalogue.json', catalogue)
    write_json(root/'ground_truth.json', dict(rules=rules, constraints=constraints,
        permissions={cid: sorted(c['allowed']) for cid, c in contexts.items()}))
    frozen = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), implementation_sha256=initial_hashes,
                  config_sha256=protocol['config_sha256'], source_files=protocol['source_files'],
                  interpreted_rules_sha256=digest(dict(rules=rules, constraints=constraints)),
                  catalogue_sha256=digest(catalogue))
    write_json(root/'freeze.json', frozen)
    for name in initial_hashes:
        target = root/'evaluated_source'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, target)
    handler = NoTruncatedLattice()
    logging.getLogger('src.biclique').addHandler(handler)
    try:
        rows, comparisons = [], []
        for seed in seeds:
            result, comparison = run_pair(seed, rules, constraints, coverage, contexts, domain, config, root/f'seed_{seed}')
            rows.extend(result)
            comparisons.append(comparison)
        if initial_hashes != source_hashes():
            raise RuntimeError('implementation changed during campaign')
        if any(hashlib.sha256(Path(v['path']).read_bytes()).hexdigest() != v['sha256'] for v in protocol['source_files'].values()):
            raise RuntimeError('input files changed during campaign')
        write_json(root/'results.json', rows)
        report(root, rows, comparisons, config)
        write_json(root/'completion.json', dict(complete=True, completed_utc=datetime.now(timezone.utc).isoformat(),
                   paired_runs=len(seeds), source_freeze_matches=True))
        files = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'artifact_hashes.json'}
        write_json(root/'artifact_hashes.json', files)
        return rows
    finally:
        logging.getLogger('src.biclique').removeHandler(handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    example = ROOT/'docs/examples/json_mining'
    parser.add_argument('--input-json', type=Path, default=example/'source.json')
    parser.add_argument('--repairs-json', type=Path, default=example/'repairs.json')
    parser.add_argument('--catalogue-json', type=Path, default=example/'catalogue.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batches', type=int, default=8)
    parser.add_argument('--review-per-batch', type=int, default=10)
    parser.add_argument('--split-seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--order-seed', type=int, default=20261025)
    parser.add_argument('--max-verification-queries', type=int, default=2_000_000)
    args = parser.parse_args()
    try:
        run_campaign(args.input_json, args.repairs_json, args.catalogue_json, args.output,
                     RuleMiningConfig(args.batches, args.review_per_batch, args.order_seed),
                     args.split_seeds, args.max_verification_queries)
    except (ExtractionInputError, ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f'JSON rule campaign failed: {exc}\n')
    print('JSON_RULE_MINING_COMPLETE', args.output, flush=True)


if __name__ == '__main__':
    main()
