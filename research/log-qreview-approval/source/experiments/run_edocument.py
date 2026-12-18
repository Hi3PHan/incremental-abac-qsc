import sys, json, time
sys.path.insert(0, ".")

from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.triage import TriageConfig

dataset_path = "../../Datasets/ABAC-Lab/DATASETS/abac-datasets/edocument.abac"

print(f"\n--- Chạy thử nghiệm trên: edocument.abac ---")

# Cấu hình thử nghiệm
# Dùng 5 batches để rút ngắn thời gian do dataset rất lớn
config = EvolutionConfig(total_batches=5, requests_per_batch=150, seed=42)
triage = TriageConfig(mode="proposed")
pipeline = PipelineConfig(triage=triage, biclique_min_support=2, review_top_k=10)

try:
    scenario = EvolutionScenario.from_abac_file_with_deletions(
        dataset_path, config, holdout_count=2, deletion_count=0
    )
    print(f"Tổng số base rules: {len(scenario.base_rules)}")
    t0 = time.time()
    result = IncrementalExperiment(scenario, pipeline).run()
    elapsed = time.time() - t0
    
    summary = result.summary
    summary["total_time_s"] = round(elapsed, 2)
    
    with open("/tmp/edocument_results.json", "w") as f:
        json.dump(summary, f, indent=2)
        
    print(f"Xong edocument trong {elapsed:.2f}s - Speedup: {summary['speedup']:.2f}x - F1: {summary['final_policy_f1']:.2f}")
except Exception as e:
    print(f"Lỗi khi chạy edocument: {e}")
