import sys, json, time
sys.path.insert(0, ".")

from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.triage import TriageConfig

datasets = [
    "../../Datasets/ABAC-Lab/DATASETS/abac-datasets/healthcare.abac",
    "../../Datasets/ABAC-Lab/DATASETS/abac-datasets/project-management.abac",
    "../../Datasets/ABAC-Lab/DATASETS/abac-datasets/eHospital_numeric.abac"
]

results = {}

for ds in datasets:
    name = ds.split("/")[-1]
    print(f"\n--- Chạy thử nghiệm trên: {name} ---")
    
    # Cấu hình thử nghiệm vừa phải cho các dataset trung bình
    config = EvolutionConfig(total_batches=6, requests_per_batch=120, seed=42)
    triage = TriageConfig(mode="proposed")
    pipeline = PipelineConfig(triage=triage, biclique_min_support=2, review_top_k=10)
    
    try:
        scenario = EvolutionScenario.from_abac_file_with_deletions(
            ds, config, holdout_count=1, deletion_count=0
        )
        t0 = time.time()
        result = IncrementalExperiment(scenario, pipeline).run()
        elapsed = time.time() - t0
        
        summary = result.summary
        summary["total_time_s"] = round(elapsed, 2)
        results[name] = summary
        print(f"Xong {name} trong {elapsed:.2f}s - F1: {summary['final_policy_f1']:.2f}")
    except Exception as e:
        print(f"Lỗi khi chạy {name}: {e}")

with open("/tmp/multi_ds_results.json", "w") as f:
    json.dump(results, f, indent=2)
