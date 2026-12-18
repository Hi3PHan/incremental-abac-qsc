"""Checks for the observable-only snapshot replay and frozen capability gate."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from evidence_snapshot import EvidenceReplay, public_records, snapshot_summary
from src.incremental.pipeline import PipelineConfig
from src.incremental.policy import PolicyRule
from src.incremental.triage import TriageConfig


class EvidenceSnapshotTests(unittest.TestCase):
    def test_public_records_never_use_reference_labels(self):
        users = {'u': {'team': 'a'}}
        objects = {'o': {'type': 'doc'}}
        tape = [dict(index=0, subject='u', object='o', action='read', truth_permit=True)]
        alternate = deepcopy(tape)
        alternate[0]['truth_permit'] = False
        a, b = public_records(tape, 0, [], users, objects), public_records(alternate, 0, [], users, objects)
        self.assertEqual(a, b)
        self.assertIsNone(a[0].ground_truth_label)

    def test_replay_structure_is_invariant_to_operational_policy(self):
        users = {'u': {'team': 'a'}, 'v': {'team': 'a'}}
        objects = {'o': {'type': 'doc'}, 'p': {'type': 'doc'}}
        tape = [dict(index=i, subject=u, object=o, action='read') for i, (u, o) in enumerate(
            [('u', 'o'), ('u', 'p'), ('v', 'o'), ('v', 'p')])]
        allowance = PolicyRule('early', (('team', frozenset({'a'})),),
                               (('type', frozenset({'doc'})),), frozenset({'read'}))
        cfg = PipelineConfig(triage=TriageConfig(mode='no_triage'), mining_evidence_mode='initial_gap')
        a, b = EvidenceReplay([], users, objects, cfg), EvidenceReplay([], users, objects, cfg)
        sa = a.process(public_records(tape, 0, [], users, objects), [], 0)
        sb = b.process(public_records(tape, 0, [allowance], users, objects), [allowance], 0)
        self.assertEqual(sa['admitted_ids'], sb['admitted_ids'])
        self.assertEqual(sa['promoted_ids'], sb['promoted_ids'])
        self.assertEqual(set(a.graphs.graph_for('read').edges), set(b.graphs.graph_for('read').edges))
        self.assertEqual(a.bicliques.index, b.bicliques.index)
        self.assertEqual(4, len(sa['active']))
        self.assertEqual([], sb['active'])

    def test_capability_gate_averages_batches_then_strategies_then_seeds(self):
        groups = []
        for seed in range(31001, 31007):
            for strategy in ['tail', 'diverse', 'random']:
                rows = []
                for batch in range(8):
                    for profile in ['M0', 'E']:
                        coverage = None if batch < 2 else (.4 if profile == 'M0' else .5)
                        rows.append(dict(dataset='edocument', seed=seed, strategy=strategy,
                                         batch=batch, profile=profile, correct_pool_coverage=coverage))
                groups.append(dict(dataset='edocument', seed=seed, rows=rows, snapshots=8,
                                   generator_cells=16, extra_right_occurrences=int(seed < 31003),
                                   lost_right_occurrences=0))
        result = snapshot_summary(groups)
        self.assertTrue(result['gate_passed'])
        edocument = next(row for row in result['datasets'] if row['dataset'] == 'edocument')
        self.assertEqual([31001, 31002], edocument['exclusive_seeds'])
        self.assertAlmostEqual(.4, edocument['means']['M0'])
        self.assertAlmostEqual(.5, edocument['means']['E'])
        for group in groups:
            if group['seed'] == 31001:
                group['extra_right_occurrences'] = 0
        self.assertFalse(snapshot_summary(groups)['gate_passed'])


if __name__ == '__main__':
    unittest.main()
