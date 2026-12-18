"""Explain frozen V4 graph FN without feeding reference rules to a miner."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.research.evaluate import Evaluator, positions
from src.research.graph_path_pilot import GraphPathMiner, GraphRule
from src.research.io import rule_json
from src.research.parser import parse


def diagnose(folder, output):
    manifest = json.loads((folder / 'manifest.json').read_text())
    results = json.loads((folder / 'results.json').read_text())
    report = []
    for family in ['healthcare', 'eWorkforce']:
        row = next(r for r in results if r['family'] == family and r['backend'] == 'path' and r['track'] == 'full_acl')
        spec = next(j for j in manifest['jobs'] if j['job_id'] == row['job_id'])
        ds = parse(ROOT / spec['dataset']['path'], allow_source_repairs=True)
        e = Evaluator(ds.catalogue)
        raw = json.loads((folder / 'jobs' / row['job_id'] / 'rules.json').read_text())
        rules = tuple(GraphRule(tuple((k, tuple(v)) for k, v in r['features']), tuple(r['actions'])) for r in raw)
        miner = GraphPathMiner(ds.catalogue, max_length=3, max_candidates=20000)
        miner.rules = rules
        truth = e.policy(ds.reference_rules)
        predicted = miner.predict(ds.catalogue)
        fn = truth & ~predicted
        assert fn.bit_count() == row['fn'], 'frozen policy mismatch'
        features = sorted(miner.index.coverage.items())
        details = []
        for index in positions(fn):
            subject, resource, action = e.permission(index)
            pair = e.ui[subject] * len(e.resources) + e.ri[resource]
            seed = 1 << pair
            negative = e.pair_all & ~e.project_action(truth, action)
            positive_collision = negative
            boolean_collision = negative
            active_features = []
            for key, bits in features:
                if bits & seed:
                    active_features.append(key)
                    positive_collision &= bits
                    boolean_collision &= bits
                else:
                    boolean_collision &= ~bits
            reason = ('positive_conjunction_expressible' if not positive_collision else
                      'needs_negative_feature' if not boolean_collision else 'feature_signature_collision')
            blockers = [e.permission(i * len(e.actions) + e.ai[action])
                        for i in list(positions(boolean_collision or positive_collision))[:3]]
            matching = [rule_json(r) for r in ds.reference_rules if e.rule(r) & (1 << index)]
            details.append(dict(permission=(subject, resource, action), reason=reason,
                positive_feature_count=len(active_features),
                positive_conjunction_deny_collisions=positive_collision.bit_count(),
                full_boolean_deny_collisions=boolean_collision.bit_count(),
                counterexample_pairs=blockers, reference_rules=matching))
        report.append(dict(family=family, dataset=row['dataset'], fn=fn.bit_count(),
            classifications=dict(Counter(d['reason'] for d in details)), details=details,
            interpretation='Positive-conjunction collision proves no positive rule in the frozen feature dictionary can cover this seed safely, regardless of greedy choice or conjunct bound. Full Boolean collision proves even negating those same features cannot separate its confirmed DENY witnesses. Reference rules are diagnostic only.'))
    output.mkdir(parents=True, exist_ok=True)
    (output / 'fn_diagnosis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps([{k: r[k] for k in ['family', 'fn', 'classifications']} for r in report], ensure_ascii=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--previous', type=Path, default=ROOT / 'outputs/research/rebac_graph_pilot_20261005_v4')
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs/research/dtrm_shared_pilot_20261005')
    args = ap.parse_args()
    diagnose(args.previous, args.output)
