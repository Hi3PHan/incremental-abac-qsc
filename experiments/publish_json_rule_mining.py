"""Replay persisted direct-JSON results and publish compact, reviewable evidence."""
from collections import Counter
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.abac_parser import Constraint
from src.incremental.json_balanced import CatalogueSemantics
from src.incremental.json_mining import encode_entities, write_json
from src.incremental.json_semantics import canonical
from src.incremental.policy import PolicyRule


def read(path):
    return json.loads(path.read_text())


def parsed_rule(row):
    return PolicyRule(row['rule_id'], tuple((k, frozenset(v)) for k, v in sorted(row['subject_conditions'].items())),
        tuple((k, frozenset(v)) for k, v in sorted(row['object_conditions'].items())),
        frozenset(row['actions']), tuple(Constraint(**c) for c in row['constraints']), source=row['source'])


def replay_audit(root):
    counts = Counter()
    complete = read(root/'completion.json')
    assert complete['complete']
    frozen = read(root/'freeze.json')
    assert all(hashlib.sha256((root/'evaluated_source'/name).read_bytes()).hexdigest() == h
               for name, h in frozen['implementation_sha256'].items())
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == h
               for name, h in frozen['implementation_sha256'].items())
    assert all(hashlib.sha256((root/'inputs'/f'{name}.json').read_bytes()).hexdigest() == row['sha256']
               for name, row in frozen['source_files'].items())
    manifest = read(root/'artifact_hashes.json')
    assert all(hashlib.sha256((root/name).read_bytes()).hexdigest() == h for name, h in manifest.items())
    catalogue = read(root/'catalogue.json')
    semantics = CatalogueSemantics(encode_entities(catalogue['subjects'], 'uid'), encode_entities(catalogue['objects'], 'rid'))
    reference = read(root/'ground_truth.json')['permissions']
    config = read(root/'preregistration.json')['config']
    raw_ids = {canonical(r['id']) for r in read(root/'inputs/source.json')}
    delta_reasons = Counter()
    missing_reasons = {mode: Counter() for mode in ['incremental', 'global']}
    for seed in read(root/'preregistration.json')['split_seeds']:
        folder = root/f'seed_{seed}'
        split = read(folder/'split.json')
        assigned = [s for g in [*split['base'], *split['targets']] for s in g['source_ids']]
        assigned += split['public_deny_ids']+split['public_constraint_ids']
        assert len(assigned) == len(set(assigned)) == len(raw_ids) and set(assigned) == raw_ids
        counts['complete_source_partitions'] += 1
        candidate_totals = {}
        final_sets = {}
        for mode in ['incremental', 'global']:
            totals = Counter()
            final_sets[mode] = {}
            for ctx in catalogue['contexts']:
                cid = ctx['id']
                leaf = folder/mode/cid
                initial = {tuple(q) for q in read(leaf/'initial_permissions.json')}
                current = set(initial)
                truth = {tuple(q) for q in reference[cid]}
                events = read(leaf/'candidates.json')
                steps = read(leaf/'batches.json')
                snapshots = read(leaf/'snapshots.json')
                assert len(steps) == len(snapshots) == (config['batches'] if mode == 'incremental' else 1)
                for step, snapshot in zip(steps, snapshots):
                    before = set(current)
                    pool = [e for e in events if e['batch'] == step['batch']]
                    actual_calls = sum(e['review_decision'] in ['approved', 'rejected'] for e in pool)
                    approvals = sum(e['review_decision'] == 'approved' for e in pool)
                    assert actual_calls == step['reviewed'] <= step['review_budget']
                    assert step['approved'] == approvals
                    assert step['candidate_count'] == len(pool)
                    for event in pool:
                        cover = semantics.cover(parsed_rule(event['rule']))
                        new_before = cover-before
                        assert event['evaluation_valid_before_review'] == (bool(new_before) and new_before <= truth)
                        assert set(event['evidence_source_ids']) <= set(step['received_source_ids'])
                        if event['review_decision'] == 'approved':
                            gain = cover-current
                            assert gain and gain <= truth and len(gain) == event['actual_new_permission_gain']
                            current.update(gain)
                            counts['replayed_approvals'] += 1
                    assert current == {tuple(q) for q in snapshot['permissions']}
                    assert current <= truth
                    counts['replayed_policy_snapshots'] += 1
                    totals['reviewed'] += actual_calls
                    totals['approved'] += approvals
                    totals['candidate_count'] += len(pool)
                    totals['valid_candidate_count'] += sum(e['evaluation_valid_before_review'] for e in pool)
                final = {tuple(q) for q in read(leaf/'permissions.json')}
                exported = set().union(*(semantics.cover(parsed_rule(r)) for r in read(leaf/'policy.json')['rules']))
                assert current == final == exported
                assert not read(leaf/'false_permissions.json')
                missing = read(leaf/'missing_permissions.json')
                assert {tuple(r['permission']) for r in missing} == truth-final
                missing_reasons[mode].update(r['reason'] for r in missing)
                final_sets[mode][cid] = final
                other_initial = {tuple(q) for q in read(folder/('global' if mode == 'incremental' else 'incremental')/cid/'initial_permissions.json')}
                assert initial == other_initial
                graph = read(leaf/'provenance.json')
                assert {tuple(r['permission']) for r in graph} == truth-initial
                assert graph == read(folder/('global' if mode == 'incremental' else 'incremental')/cid/'provenance.json')
                for prefix in read(leaf/'incremental_audit.json'):
                    assert prefix['exact_bicliques_equal'] and prefix['exact_candidates_equal']
                    counts['exact_prefix_checks'] += 1
                counts['verified_exports'] += 1
            row = next(r for r in read(folder/'results.json') if r['mode'] == mode)
            assert all(row[k] == v for k, v in totals.items())
            permissions = {(cid, *q) for cid, qs in final_sets[mode].items() for q in qs}
            all_truth = {(cid, *q) for cid, qs in reference.items() for q in qs}
            delta = set().union(*({tuple(q) for q in t['delta']} for t in split['targets'])) if split['targets'] else set()
            assert row['true_positive_permissions'] == len(permissions & all_truth)
            assert row['false_negative_permissions'] == len(all_truth-permissions)
            assert row['recovered_permissions'] == len(permissions & delta)
            assert row['recovered_targets'] == sum({tuple(q) for q in t['delta']} <= permissions for t in split['targets'])
            candidate_totals[mode] = totals
        comparison = read(folder/'comparison.json')
        for ctx in comparison['contexts']:
            cid = ctx['context']
            a, b = final_sets['incremental'][cid], final_sets['global'][cid]
            assert {tuple(e['permission']) for e in ctx['incremental_only']} == a-b
            assert {tuple(e['permission']) for e in ctx['global_only']} == b-a
            for side in ['incremental_only', 'global_only']:
                delta_reasons.update(side+'/'+r['other_branch_history'] for r in ctx[side])
        counts['verified_pairs'] += 1
    tests_expected = len(read(root/'preregistration.json')['split_seeds'])*len(catalogue['contexts'])*config['batches']
    assert counts['exact_prefix_checks'] == tests_expected
    return dict(passed=True, audited_utc=datetime.now(timezone.utc).isoformat(), counts=dict(counts),
                source_snapshot_matches=True, complete_input_source_rows=len(raw_ids),
                difference_history=dict(delta_reasons),
                missing_history={k: dict(v) for k, v in missing_reasons.items()},
                evaluator_scope='Persisted approval replay using the frozen project semantics; not a second independent evaluator.')


def publish(root, output, tests_log):
    audit = replay_audit(root)
    tests = tests_log.read_text()
    match = re.search(r'Ran (\d+) tests', tests)
    if not match or not tests.rstrip().endswith('OK'):
        raise ValueError('a completed passing test log is required')
    audit['tests_passed'] = int(match[1])
    if output.exists():
        raise ValueError('a new evidence output directory is required')
    output.mkdir(parents=True)
    for name in ['RESULTS.md', 'summary.json', 'results.json', 'verification.json', 'preregistration.json',
                 'freeze.json', 'preparation.json', 'phase_timings.json', 'completion.json']:
        shutil.copy2(root/name, output/name)
    shutil.copy2(tests_log, output/'tests.log')
    shutil.copy2(Path(__file__), output/'publisher_snapshot.py')
    write_json(output/'audit.json', audit)
    rows = read(root/'results.json')
    with (output/'results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = read(root/'summary.json')
    diffs = []
    for comp in summary['comparisons']:
        seed = comp['seed']
        for name in ['comparison.json', 'split.json', 'progress_by_json_received.json']:
            target = output/f'seed_{seed}'/name
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(root/f'seed_{seed}'/name, target)
        a = next(r for r in rows if r['seed'] == seed and r['mode'] == 'incremental')
        b = next(r for r in rows if r['seed'] == seed and r['mode'] == 'global')
        diffs.append(dict(seed=seed, incremental_only=comp['incremental_only'], global_only=comp['global_only'],
            jaccard=comp['jaccard'], **{k: a[k]-b[k] if a[k] is not None and b[k] is not None else None for k in ['semantic_recall', 'semantic_f1',
                'permission_recovery_rate', 'full_target_recovery', 'review_precision', 'candidate_precision', 'reviewed', 'final_wsc']}))
    with (output/'paired_differences.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(diffs[0]))
        writer.writeheader(); writer.writerows(diffs)
    lines = ['', '## Đọc sai khác giữa hai cách chạy', '',
        'Các số đếm quyền dưới đây được tính riêng theo seed/context; một quyền ở hai seed là hai quan sát trong tổng này.', '',
        '| Phân nhóm hậu kiểm | Số quyền |', '|---|---:|']
    for reason, count in sorted(audit['difference_history'].items()):
        lines.append(f'| {reason} | {count} |')
    lines.extend(['', '| Quyền cuối còn thiếu | Gia tăng | Toàn cục |', '|---|---:|---:|'])
    for reason in ['no_generated_candidate', 'only_invalid_candidates', 'valid_candidate_not_accepted']:
        lines.append(f"| {reason} | {audit['missing_history']['incremental'].get(reason, 0)} | {audit['missing_history']['global'].get(reason, 0)} |")
    lines.extend(['',
        '“Only invalid candidates” nghĩa là quyền từng nằm trong phạm vi candidate nhưng mọi candidate chứa quyền đó đều đề xuất thêm quyền ngoài ground truth tại thời điểm đánh giá. Reviewer đã từ chối các proposal đó.',
        'Một candidate hợp lệ ở prefix có thể không xuất hiện dưới cùng dạng sau khi toàn bộ dữ liệu được gom vào graph. Policy hiện tại và lịch review cũng khác nhau. Các kiểm tra trên cùng graph/policy đã tách riêng tính đúng của cập nhật cục bộ khỏi chênh lệch kết quả end-to-end. Không gán toàn bộ chênh lệch cho một nguyên nhân nhân quả duy nhất.',
        '', f"Replay lại {audit['counts']['replayed_policy_snapshots']} snapshot, {audit['counts']['replayed_approvals']} approval và {audit['counts']['verified_exports']} export; {audit['tests_passed']} kiểm thử đạt. Xem audit.json và paired_differences.csv.",
        '', '## Tái lập', '',
        'Chạy từ thư mục dự án; thư mục output phải mới:', '', '```bash',
        '.research-venv/bin/python experiments/evaluate_json_rule_mining.py --output outputs/json_rule_mining_reproduction',
        '.research-venv/bin/python -m unittest tests.test_json_rule_mining tests.test_json_followup tests.test_json_balanced tests.test_json_mining_improvements tests.test_json_mining tests.test_extracted_json tests.test_pipeline tests.test_review_selection tests.test_compaction -v > outputs/json_rule_mining_reproduction/tests.log 2>&1',
        '.research-venv/bin/python experiments/publish_json_rule_mining.py --root outputs/json_rule_mining_reproduction --output docs/evidence/json-rule-mining-reproduction --tests-log outputs/json_rule_mining_reproduction/tests.log',
        '```', '',
        f'Dữ liệu chi tiết của lượt hiện tại: {root.resolve()}. Nguồn, cấu hình và source snapshot đã được khóa trước khi chạy. Gói này giữ kết quả gọn; policy/candidate/provenance đầy đủ nằm trong thư mục dữ liệu chi tiết.'])
    # A test log added to a raw campaign after its manifest is created is an
    # additional file, not a change to a hashed input/result. replay_audit checks
    # every original manifest entry and leaves the raw campaign untouched.
    (output/'RESULTS.md').write_text((output/'RESULTS.md').read_text()+'\n'.join(lines)+'\n')
    write_json(output/'artifact_hashes.json', {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(output.rglob('*')) if p.is_file() and p.name != 'artifact_hashes.json'})
    print('JSON_RULE_EVIDENCE_PUBLISHED', json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--tests-log', required=True, type=Path)
    args = parser.parse_args()
    publish(args.root, args.output, args.tests_log)
