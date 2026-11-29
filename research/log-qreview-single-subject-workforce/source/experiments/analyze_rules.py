import sys
sys.path.insert(0, ".")

from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.triage import TriageConfig

dataset_path = "../../Datasets/ABAC-Lab/DATASETS/abac-datasets/university.abac"

config = EvolutionConfig(total_batches=8, requests_per_batch=120, seed=42)
triage = TriageConfig(mode="proposed")
pipeline = PipelineConfig(triage=triage, biclique_min_support=2, review_top_k=10)

scenario = EvolutionScenario.from_abac_file_with_deletions(
    dataset_path, config, holdout_count=2, deletion_count=0
)
experiment = IncrementalExperiment(scenario, pipeline)
result = experiment.run()

print("=== BÁO CÁO SỐ LƯỢNG & WSC ===")
print(f"Ground Truth Rules: {len(scenario.base_rules)}")
print(f"Mined Rules: {result.summary['final_policy_rules']}")
print(f"Mined WSC: {result.summary['final_policy_wsc']}")
print(f"F1 Score: {result.summary['final_policy_f1']}")

print("\n=== CÁC LUẬT MỚI ĐƯỢC MINED LÊN (Khác với base_rules) ===")
# Các luật mined lên nằm trong candidate_events với trạng thái approved
mined_events = [e for e in result.candidate_events if e["review_decision"] == "approved"]
for i, e in enumerate(mined_events):
    print(f"Rule {i+1}:")
    print(e)
    print()
