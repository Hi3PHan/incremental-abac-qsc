"""Post-selection diagnosis of all viewed JSON seeds; no discovery decisions."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.abac_parser import Constraint
from src.incremental.json_balanced import CatalogueSemantics, reference_aliases
from src.incremental.json_mining import encode_entities, read_document, write_json
from src.incremental.policy import PolicyRule


def event_rule(row):
    return PolicyRule(row['candidate_id'],
        tuple((k, frozenset(v)) for k, v in ast.literal_eval(row['subject_conditions'])),
        tuple((k, frozenset(v)) for k, v in ast.literal_eval(row['object_conditions'])),
        frozenset([row['action']]),
        tuple(Constraint(*c) for c in ast.literal_eval(row['constraints'])))


def initial_permissions(rows):
    # The audited adapter groups exact uid x rid x action grants.
    return {(s, o, a) for r in rows for s in r['subject_conditions']['uid']
            for o in r['object_conditions']['rid'] for a in r['actions']}


def diagnose(root, output):
    if output.exists():
        raise ValueError('diagnosis output must be new')
    catalogue = read_document(root/'catalogue.json')
    contexts = [c['id'] for c in catalogue['contexts']]
    rows, budgets, funnels, tapes = [], [], [], []
    for cohort in ['development', 'confirmation', 'sensitivity_requests', 'sensitivity_batches']:
        for seed_folder in sorted((root/cohort).glob('seed_*')):
            seed = int(seed_folder.name[5:])
            split = read_document(seed_folder/'split.json')
            for cid in contexts:
                tape = read_document(seed_folder/cid/'tape.json')
                missing = {tuple(q[1:]) for t in split['targets'] for q in t['delta'] if q[0] == cid}
                observed = {tuple(q) for b in tape[2:] for q in b}
                tapes.append(dict(cohort=cohort, seed=seed, context=cid,
                    requests=sum(map(len,tape)), unique_requests=len({tuple(q) for b in tape for q in b}),
                    missing=len(missing), missing_observed=len(missing & observed)))
                for profile in ['evidence-v2', 'evidence-v3-g', 'evidence-v3-rq5g']:
                    leaf = seed_folder/cid/profile/'local'
                    if not leaf.exists():
                        continue
                    users = encode_entities(catalogue['subjects'], 'uid')
                    if profile != 'evidence-v2': users = reference_aliases(users)
                    sem = CatalogueSemantics(users, encode_entities(catalogue['objects'], 'rid'))
                    current = initial_permissions(read_document(seed_folder/cid/'initial_policy.json'))
                    initial = set(current)
                    events = read_document(leaf/'candidates.json')
                    counts = Counter(); sources = Counter(); rejected = Counter()
                    gains = []; batch_counts = defaultdict(Counter); cumulative = 0
                    for event in events:
                        decision = event['review_decision']; counts[decision] += 1
                        if decision not in ['approved', 'rejected']: continue
                        cumulative += 1
                        sources[event['source']+'/'+decision] += 1
                        batch_counts[event['batch_id']][decision] += 1
                        if decision == 'approved':
                            cover = sem.cover(event_rule(event))
                            added = cover-current
                            if not added: raise AssertionError('empty approval during replay')
                            gains.append(len(added)); current.update(added)
                        else: rejected[event['canonical_signature']] += 1
                        budgets.append(dict(cohort=cohort,seed=seed,context=cid,profile=profile,
                            batch=event['batch_id'],reviews=cumulative,
                            recovered_permissions=len(current & missing)))
                    expected = {tuple(q) for q in read_document(leaf/'permissions.json')}
                    if current != expected: raise AssertionError('ledger replay differs from final policy')
                    aggregate = dict(cohort=cohort,seed=seed,context=cid,profile=profile,
                        approved=counts['approved'], rejected=counts['rejected'],
                        reviewed=counts['approved']+counts['rejected'],
                        repeated_rejections=sum(v-1 for v in rejected.values()),
                        unique_new_permissions=len(current-initial),
                        target_recovered=len(current & missing),target_permissions=len(missing),
                        exact_new_allow_sum=sum(gains), approval_gains=gains,
                        decisions=dict(counts),source_decisions=dict(sources),
                        batches={str(k):dict(v) for k,v in batch_counts.items()})
                    rows.append(aggregate)
                    history = {}
                    for event in read_document(leaf/'permission_trace.json'):
                        if not event['active']: continue
                        q = tuple(event['permission']); item = history.setdefault(q, Counter())
                        item['valid'] |= event['valid_proposal']
                        for key in ['gate','triage','graph','generated']: item[key] |= event[key]
                        item['covered'] = event['covered_after']
                    reasons = Counter()
                    for q,item in history.items():
                        if item['covered']: continue
                        if item['valid']: reason = 'correct_unaccepted'
                        elif q not in observed: reason = 'unobserved_no_correct_proposal'
                        elif not item['gate']: reason = 'observed_not_gate'
                        elif not item['triage']: reason = 'gate_not_triage'
                        elif not item['graph']: reason = 'triage_no_graph'
                        elif not item['generated']: reason = 'graph_no_generated_proposal'
                        else: reason = 'only_invalid_proposals'
                        reasons[reason] += 1
                    if sum(reasons.values()) != len(missing-current):
                        raise AssertionError('missing-permission partition is incomplete')
                    funnels.append(dict(cohort=cohort,seed=seed,context=cid,profile=profile,reasons=dict(reasons)))
    write_json(output/'review_diagnosis.json',rows)
    write_json(output/'review_budget_curves.json',budgets)
    write_json(output/'missing_funnel.json',funnels)
    write_json(output/'tape_composition.json',tapes)
    with (output/'review_summary.csv').open('w',newline='') as f:
        fields=['cohort','seed','context','profile','approved','rejected','reviewed','repeated_rejections',
                'unique_new_permissions','target_recovered','target_permissions','exact_new_allow_sum']
        writer=csv.DictWriter(f,fields,extrasaction='ignore',lineterminator='\n');writer.writeheader();writer.writerows(rows)
    write_json(output/'audit.json',dict(replayed_context_profiles=len(rows),
        exact_policy_replay=True,complete_missing_partition=True,
        note='Post-selection descriptive analysis; all these seeds are viewed.'))
    print('DIAGNOSIS_COMPLETE',len(rows),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'outputs/json_balanced_20261024')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();diagnose(a.root,a.output)
