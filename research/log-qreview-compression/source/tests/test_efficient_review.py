from copy import deepcopy
from dataclasses import replace
from itertools import combinations
from pathlib import Path
import unittest

from src.incremental.candidates import CandidateConfig
from src.incremental.models import Candidate
from src.incremental.policy import PolicyRule,SemanticCache,policy_semantics
from src.incremental.review import oracle_review
from src.incremental.evolution import EvolutionConfig,EvolutionScenario
from src.incremental.replay import ReplayScenario,build_tape
from src.incremental.pipeline import PipelineConfig,IncrementalExperiment
from src.incremental.metrics import UsageAudit


class EfficientReviewTests(unittest.TestCase):
    def test_same_outcomes_order_and_features_across_approvals_rejections_and_filters(self):
        users={str(i):{"team":str(i%2)} for i in range(6)}
        objects={str(i):{"type":str(i%2)} for i in range(4)}
        truth=[PolicyRule("truth",(("team",frozenset({"0"})),),(),frozenset({"read"})),
               PolicyRule("write",(),(("type",frozenset({"1"})),),frozenset({"write"}))]
        rules=[]
        for s in [(),(("team",frozenset({"0"})),),(("team",frozenset({"1"})),)]:
            for o in [(),(("type",frozenset({"0"})),),(("type",frozenset({"1"})),)]:
                for a in ["read","write"]:
                    rules.append(PolicyRule(str(len(rules)),s,o,frozenset({a})))
        candidates=[Candidate(str(i),r,frozenset(),frozenset()) for i,r in enumerate(rules)]
        requested={(str(i),str(j),a) for i in range(4) for j in range(3) for a in ['read','write']}
        for risk in (0.5,1.0):
            for request in (None,requested,set()):
                outcomes=[]
                for efficient in (False,True):
                    pool=deepcopy(candidates);current=[]
                    result=oracle_review(pool,current,truth,users,objects,12,
                        semantic_cache=SemanticCache(maxsize=4),budget_aware=True,requested=request,
                        max_expansion_risk=risk,efficient=efficient,
                        rerank=lambda p:sorted(p,key=lambda c:(-c.demand_coverage,c.candidate_id)))
                    outcomes.append((result.review_order,result.outcomes,[r.canonical_key for r in current],
                                     [(c.demand_coverage,c.expansion_risk,c.reliability,c.new_allow_count) for c in pool]))
                self.assertEqual(outcomes[0],outcomes[1])

    def test_full_pipeline_all_batch_policies_and_reviews_are_identical(self):
        data=Path(__file__).resolve().parents[1]/"datasets/abac-datasets/university.abac"
        source=EvolutionScenario.from_abac_file(data,EvolutionConfig(seed=301),holdout_count=2)
        tape=build_tape(source);results=[]
        for efficient in (False,True):
            config=PipelineConfig(diagnostics=False,budget_aware_review=True,semantic_subsumption=True,
                union_subsumption=True,extended_compaction=True,efficient_review=efficient,
                candidate=CandidateConfig(scoring_mode="ahp",drop_one_generalization=True,
                                          simplify_before_generalization=True))
            result=IncrementalExperiment(ReplayScenario(source,tape,120),config).run()
            results.append(result)
        self.assertEqual([[r.canonical_key for r in b] for b in results[0].policy_snapshots],
                         [[r.canonical_key for r in b] for b in results[1].policy_snapshots])
        for k in ("total_reviewed","total_approved","heldout_recovery_rate","target_coverage_macro","final_policy_wsc"):
            self.assertEqual(results[0].summary[k],results[1].summary[k])
        self.assertEqual(results[0].usage_exposure,results[1].usage_exposure)

    def test_cached_usage_exposure_has_same_result(self):
        users={"u":{"t":"a"},"v":{"t":"b"}};objects={"o":{}}
        rule=PolicyRule("r",(("t",frozenset({"a"})),),(),frozenset({"read"}))
        usage=UsageAudit();usage.observed["r"].add(("u","o","read"))
        self.assertEqual(usage.exposure([rule],users,objects),
                         usage.exposure([rule],users,objects,semantic_cache=SemanticCache()))


if __name__=="__main__":unittest.main()
