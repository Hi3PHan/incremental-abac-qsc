from dataclasses import replace
import unittest

from src.incremental.evolution import EvolutionScenario,EvolutionConfig,PolicyChange
from src.incremental.exposure import exposure_tape,WindowReplayScenario
from src.incremental.policy import PolicyRule,policy_semantics
from src.incremental.models import GroundTruthLabel


class ExposureTests(unittest.TestCase):
    def source(self):
        users={"a":{"team":"x"},"b":{"team":"x"},"c":{"team":"y"}}
        objects={"o":{},"p":{}}
        base=PolicyRule("base",(("team",frozenset({"y"})),),(),frozenset({"read"}))
        target=replace(base,rule_id="target",subject_conditions=(("team",frozenset({"x"})),))
        return EvolutionScenario(users,objects,[base],[PolicyChange(1,target)],
                                 EvolutionConfig(total_batches=4,seed=301))

    def test_doses_are_nested_without_changing_windows_or_activation(self):
        source=self.source()
        background=[dict(index=i,subject="c",object="o",action="read",truth_permit=True) for i in range(480)]
        tapes=[exposure_tape(source,background,c) for c in (0.25,0.5,1.0)]
        sets=[]
        for tape in tapes:
            sets.append({(x["subject"],x["object"],x["action"]) for x in tape if x["subject"]!="c"})
            self.assertEqual(list(range(len(tape))),[x["index"] for x in tape])
            scenario=WindowReplayScenario(source,tape)
            self.assertEqual(4,scenario.config.total_batches)
            self.assertEqual(1,scenario.changes[0].batch_id)
            for batch in range(4):
                truth=policy_semantics(source.ground_truth_rules(batch),source.users,source.objects)
                for record in scenario.generate_batch(batch,source.initial_policy(),0):
                    self.assertEqual(record.request.permission in truth,
                                     record.ground_truth_label in {GroundTruthLabel.UNMET_DEMAND,GroundTruthLabel.VALID_PERMIT})
        self.assertEqual([1,2,4],list(map(len,sets)))
        self.assertLess(sets[0],sets[1])
        self.assertLess(sets[1],sets[2])

    def test_original_target_evidence_is_replaced_not_added_to_dose(self):
        source=self.source()
        background=[dict(index=i,subject="a",object="o",action="read",truth_permit=True) for i in range(120,480)]
        tape=exposure_tape(source,background,0.25)
        self.assertEqual(1,len(tape))


if __name__=="__main__":
    unittest.main()
